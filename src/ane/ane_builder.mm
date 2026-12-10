#include "ane_builder.hpp"
#include "ane_mlp.hpp"
#include "ane_policy.hpp"
#include "ane_runtime.hpp"
#include "../core/memory_governor.hpp"
#include "json.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace fs = std::filesystem;

namespace mi {

namespace {

// ---------------------------------------------------------------------------
// Minimal CoreML MIL BlobStorage v2 writer (weights/weight.bin), reusable across layers after reset()
// ---------------------------------------------------------------------------
class BlobWriter {
public:
    static constexpr uint32_t kDTypeFP16  = 1u;
    static constexpr uint32_t kDTypeInt4  = 8u;
    static constexpr uint32_t kDTypeUInt4 = 11u;

    BlobWriter() { reset(); }

    void reserve(size_t bytes) { buf_.reserve(bytes); }

    void reset() {
        buf_.resize(64u);
        std::memset(buf_.data(), 0, 64u);
        count_ = 0;
    }

    uint64_t add_blob(uint32_t mil_dtype, const void* data, size_t nbytes) {
        align64();
        uint64_t meta_off = buf_.size();
        uint64_t data_off = meta_off + 64u;
        buf_.resize(meta_off + 64u);
        std::memset(buf_.data() + meta_off, 0, 64u);

        uint32_t sentinel = 0xDEADBEEFu;
        uint64_t sz64 = static_cast<uint64_t>(nbytes);
        std::memcpy(buf_.data() + meta_off + 0,  &sentinel, 4);
        std::memcpy(buf_.data() + meta_off + 4,  &mil_dtype, 4);
        std::memcpy(buf_.data() + meta_off + 8,  &sz64, 8);
        std::memcpy(buf_.data() + meta_off + 16, &data_off, 8);

        if (nbytes > 0) {
            size_t old_sz = buf_.size();
            buf_.resize(old_sz + nbytes);
            std::memcpy(buf_.data() + old_sz, data, nbytes);
        }
        align64();
        ++count_;
        return meta_off;
    }

    bool write_to(const std::string& path) {
        uint32_t ver = 2u;
        std::memcpy(buf_.data() + 0, &count_, 4);
        std::memcpy(buf_.data() + 4, &ver, 4);
        int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) return false;
        mi::set_fd_nocache(fd);
        const uint8_t* p = buf_.data();
        size_t rem = buf_.size();
        while (rem > 0) {
            ssize_t n = ::write(fd, p, rem);
            if (n < 0) {
                if (errno == EINTR) continue;
                ::close(fd);
                return false;
            }
            if (n == 0) { ::close(fd); return false; }
            p += static_cast<size_t>(n);
            rem -= static_cast<size_t>(n);
        }
        if (::fsync(fd) != 0) {
            ::close(fd);
            return false;
        }
        return ::close(fd) == 0;
    }

private:
    void align64() {
        size_t rem = buf_.size() & 63u;
        if (rem != 0u) {
            size_t pad = 64u - rem;
            size_t old_sz = buf_.size();
            buf_.resize(old_sz + pad);
            std::memset(buf_.data() + old_sz, 0, pad);
        }
    }
    std::vector<uint8_t> buf_;
    uint32_t count_ = 0;
};

bool write_bytes_fd(const std::string& path, const void* data, size_t nbytes) {
    int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;
    mi::set_fd_nocache(fd);
    const uint8_t* p = reinterpret_cast<const uint8_t*>(data);
    size_t rem = nbytes;
    while (rem > 0) {
        ssize_t n = ::write(fd, p, rem);
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            return false;
        }
        if (n == 0) { ::close(fd); return false; }
        p += static_cast<size_t>(n);
        rem -= static_cast<size_t>(n);
    }
    if (::fsync(fd) != 0) {
        ::close(fd);
        return false;
    }
    return ::close(fd) == 0;
}

struct ThreadJoinGuard {
    std::vector<std::thread>& threads;
    std::atomic<bool>& stop_flag;
    bool stop_val = true;
    bool active = true;
    void dismiss() noexcept { active = false; }
    ~ThreadJoinGuard() {
        if (active) {
            stop_flag.store(stop_val, std::memory_order_relaxed);
        }
        for (auto& th : threads) {
            if (th.joinable()) th.join();
        }
    }
};

struct AdvisoryFileLock {
    int fd = -1;
    bool acquire(const std::string& lock_path) {
        fd = ::open(lock_path.c_str(), O_CREAT | O_RDWR, 0644);
        if (fd < 0) return false;
        while (::flock(fd, LOCK_EX) != 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            fd = -1;
            return false;
        }
        return true;
    }
    ~AdvisoryFileLock() {
        if (fd >= 0) {
            ::flock(fd, LOCK_UN);
            ::close(fd);
        }
    }
};

uint64_t fnv1a_update(uint64_t h, const void* data, size_t len) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ull;
    }
    return h;
}

bool is_safe_tag(const std::string& tag) {
    if (tag.empty() || tag.size() > 64u || tag == "." || tag == ".." ||
        tag.find("..") != std::string::npos) {
        return false;
    }
    for (unsigned char c : tag) {
        if (!(std::isalnum(c) || c == '_' || c == '-' || c == '.')) return false;
    }
    return true;
}

std::atomic<uint64_t> g_tmp_seq{0};

void cleanup_stale_tmp_entries(const std::string& out_dir) {
    std::error_code ec;
    for (auto it = fs::directory_iterator(out_dir, ec); !ec && it != fs::directory_iterator(); it.increment(ec)) {
        std::string name = it->path().filename().string();
        size_t pos = name.find(".tmp.");
        if (pos == std::string::npos) pos = name.find(".bak.");
        if (pos == std::string::npos) continue;
        size_t p_start = pos + 5u;
        if (p_start >= name.size() || !std::isdigit(static_cast<unsigned char>(name[p_start]))) continue;
        long long pid_ll = 0;
        size_t i = p_start;
        while (i < name.size() && std::isdigit(static_cast<unsigned char>(name[i]))) {
            pid_ll = pid_ll * 10 + (name[i] - '0');
            if (pid_ll > 100000000LL) break;
            ++i;
        }
        if (pid_ll <= 0 || pid_ll == static_cast<long long>(::getpid())) continue;
        if (::kill(static_cast<pid_t>(pid_ll), 0) == -1 && errno == ESRCH) {
            std::error_code ec_rm;
            fs::remove_all(it->path(), ec_rm);
        }
    }
}

// ---------------------------------------------------------------------------
// Minimal CoreML coremldata.bin writer (iOS18 / spec v9 MILProgram archive)
// ---------------------------------------------------------------------------
void pb_varint(std::vector<uint8_t>& out, uint64_t v) {
    while (v >= 0x80u) {
        out.push_back(static_cast<uint8_t>((v & 0x7Fu) | 0x80u));
        v >>= 7;
    }
    out.push_back(static_cast<uint8_t>(v));
}

void pb_bytes_field(std::vector<uint8_t>& out, uint32_t field_num, const void* data, size_t len) {
    pb_varint(out, (static_cast<uint64_t>(field_num) << 3) | 2u);
    pb_varint(out, static_cast<uint64_t>(len));
    const uint8_t* p = reinterpret_cast<const uint8_t*>(data);
    out.insert(out.end(), p, p + len);
}

std::vector<uint8_t> pb_feature_fp16_dims(const std::string& name, const std::vector<int64_t>& dims) {
    std::vector<uint8_t> shape_packed;
    for (int64_t d : dims) {
        pb_varint(shape_packed, static_cast<uint64_t>(d));
    }

    std::vector<uint8_t> arr;
    pb_bytes_field(arr, 1u, shape_packed.data(), shape_packed.size());
    pb_varint(arr, (2u << 3) | 0u);
    pb_varint(arr, 65552u); // ArrayDataType::FLOAT16

    std::vector<uint8_t> ftype;
    pb_bytes_field(ftype, 5u, arr.data(), arr.size());

    std::vector<uint8_t> fdesc;
    pb_bytes_field(fdesc, 1u, name.data(), name.size());
    pb_bytes_field(fdesc, 3u, ftype.data(), ftype.size());
    return fdesc;
}

std::vector<uint8_t> make_coremldata_bin_io(const std::string& in_name, const std::vector<int64_t>& in_dims,
                                            const std::string& out_name, const std::vector<int64_t>& out_dims) {
    std::vector<uint8_t> proto;
    auto in_fd = pb_feature_fp16_dims(in_name, in_dims);
    auto out_fd = pb_feature_fp16_dims(out_name, out_dims);
    pb_bytes_field(proto, 1u, in_fd.data(), in_fd.size());
    pb_bytes_field(proto, 10u, out_fd.data(), out_fd.size());

    std::vector<uint8_t> buf;
    buf.reserve(83u + proto.size() + 16u);
    auto push_u32 = [&](uint32_t v) {
        uint8_t b[4]; std::memcpy(b, &v, 4); buf.insert(buf.end(), b, b + 4);
    };
    auto push_u64 = [&](uint64_t v) {
        uint8_t b[8]; std::memcpy(b, &v, 8); buf.insert(buf.end(), b, b + 8);
    };
    auto push_zeros = [&](size_t n) { buf.insert(buf.end(), n, 0u); };

    push_u32(502u);
    push_u32(9u);
    push_zeros(20u);
    push_u64(7u);
    const char* gen = "generic";
    buf.insert(buf.end(), gen, gen + 7);
    push_u32(9u);
    push_zeros(28u);
    push_u64(proto.size());
    buf.insert(buf.end(), proto.begin(), proto.end());
    push_u32(502u);
    push_zeros(12u);
    return buf;
}

std::vector<uint8_t> make_coremldata_bin(int rows, int pw, int hid, bool conv4d = false) {
    return make_coremldata_bin_io(
        "x", conv4d ? std::vector<int64_t>{1, pw, 1, rows} : std::vector<int64_t>{rows, pw},
        "down_proj", conv4d ? std::vector<int64_t>{1, hid, 1, rows} : std::vector<int64_t>{rows, hid});
}

bool write_npy_f16(const std::string& path, const std::vector<uint16_t>& vals) {
    std::string dict = "{'descr': '<f2', 'fortran_order': False, 'shape': (" +
                       std::to_string(vals.size()) + ",), }";
    size_t total_hdr = 10u + dict.size() + 1u;
    size_t pad = (64u - (total_hdr & 63u)) & 63u;
    dict.append(pad, ' ');
    dict.push_back('\n');

    std::vector<uint8_t> out;
    out.reserve(10u + dict.size() + vals.size() * 2u);
    const char magic[8] = {'\x93', 'N', 'U', 'M', 'P', 'Y', '\x01', '\x00'};
    uint16_t hlen = static_cast<uint16_t>(dict.size());
    out.insert(out.end(), magic, magic + 8);
    out.push_back(static_cast<uint8_t>(hlen & 0xFFu));
    out.push_back(static_cast<uint8_t>((hlen >> 8) & 0xFFu));
    out.insert(out.end(), dict.begin(), dict.end());
    const uint8_t* vp = reinterpret_cast<const uint8_t*>(vals.data());
    out.insert(out.end(), vp, vp + vals.size() * 2u);
    return write_bytes_fd(path, out.data(), out.size());
}

// ---------------------------------------------------------------------------
// Read-only mmap pool of safetensors shards, shared by all workers (CPU only, no Metal buffers)
// ---------------------------------------------------------------------------
struct RawTensorMeta {
    DType dtype = DType::UNKNOWN;
    std::vector<int64_t> shape;
    size_t data_off = 0;
    size_t nbytes = 0;
};

struct RawShard {
    std::string path;
    void* ptr = nullptr;
    size_t size = 0;
    std::unordered_map<std::string, RawTensorMeta> metas;

    RawShard() = default;
    ~RawShard() { close(); }
    RawShard(const RawShard&) = delete;
    RawShard& operator=(const RawShard&) = delete;
    void close() {
        if (ptr && ptr != MAP_FAILED) {
            munmap(ptr, size);
            ptr = nullptr;
            size = 0;
        }
        metas.clear();
        path.clear();
    }
    bool open_file(const std::string& p) {
        if (path == p && ptr) return true;
        close();
        int fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < 16) { ::close(fd); return false; }
        size_t fsz = static_cast<size_t>(st.st_size);
        void* m = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (m == MAP_FAILED) return false;
        madvise(m, fsz, MADV_SEQUENTIAL);
        const uint8_t* base = reinterpret_cast<const uint8_t*>(m);
        uint64_t hlen = 0;
        std::memcpy(&hlen, base, 8);
        if (fsz < 8u || hlen > fsz - 8u) { munmap(m, fsz); return false; }
        std::unordered_map<std::string, RawTensorMeta> parsed_metas;
        try {
            std::string_view hsv(reinterpret_cast<const char*>(base + 8), static_cast<size_t>(hlen));
            Json hdr = parse_json(hsv);
            size_t data_base = 8u + static_cast<size_t>(hlen);
            for (const auto& kv : hdr.as_object()) {
                if (kv.first == "__metadata__") continue;
                const Json& obj = kv.second;
                RawTensorMeta tm;
                tm.dtype = parse_dtype(obj["dtype"].as_string());
                for (const auto& s : obj["shape"].as_array()) {
                    int64_t dim = s.as_int();
                    if (dim < 0) { munmap(m, fsz); return false; }
                    tm.shape.push_back(dim);
                }
                const auto& offs = obj["data_offsets"].as_array();
                if (offs.size() != 2) { munmap(m, fsz); return false; }
                int64_t b0_i = offs[0].as_int();
                int64_t b1_i = offs[1].as_int();
                if (b0_i < 0 || b1_i < b0_i) { munmap(m, fsz); return false; }
                size_t b0 = static_cast<size_t>(b0_i);
                size_t b1 = static_cast<size_t>(b1_i);
                if (b1 > fsz - data_base) { munmap(m, fsz); return false; }
                tm.data_off = data_base + b0;
                tm.nbytes = b1 - b0;
                parsed_metas.emplace(kv.first, std::move(tm));
            }
        } catch (...) {
            munmap(m, fsz);
            return false;
        }
        metas = std::move(parsed_metas);
        path = p;
        ptr = m;
        size = fsz;
        return true;
    }
};

struct ShardPool {
    std::unordered_map<std::string, std::unique_ptr<RawShard>> shards;

    bool load_needed(const std::string& model_dir,
                     const std::unordered_map<std::string, std::string>& wmap,
                     const std::string& pfx,
                     const std::vector<int>& layers) {
        std::unordered_set<std::string> files_set;
        static const char* kProjs[3] = { "gate_proj", "up_proj", "down_proj" };
        static const char* kSufs[3]  = { ".weight", ".scales", ".biases" };
        for (int L : layers) {
            std::string pre = pfx + "layers." + std::to_string(L) + ".mlp.";
            for (const char* pr : kProjs) {
                for (const char* sf : kSufs) {
                    auto it = wmap.find(pre + pr + sf);
                    if (it != wmap.end()) files_set.insert(it->second);
                }
            }
        }
        return open_files(model_dir, std::vector<std::string>(files_set.begin(), files_set.end()));
    }

    // Opens the shards that hold the given tensors (each name with its .weight, .scales and .biases).
    bool load_tensors(const std::string& model_dir,
                      const std::unordered_map<std::string, std::string>& wmap,
                      const std::vector<std::string>& prefixes) {
        std::unordered_set<std::string> files_set;
        for (const std::string& p : prefixes) {
            for (const char* sf : {".weight", ".scales", ".biases"}) {
                auto it = wmap.find(p + sf);
                if (it != wmap.end() && !shards.count(it->second)) files_set.insert(it->second);
            }
        }
        if (files_set.empty()) return true;
        return open_files(model_dir, std::vector<std::string>(files_set.begin(), files_set.end()));
    }

    bool open_files(const std::string& model_dir, const std::vector<std::string>& files) {
        if (files.empty()) return false;

        std::error_code ec_base;
        fs::path base_canon = fs::weakly_canonical(fs::path(model_dir), ec_base);
        if (ec_base) return false;
        std::vector<std::string> safe_paths(files.size());
        for (size_t i = 0; i < files.size(); ++i) {
            const std::string& rel = files[i];
            if (rel.empty() || rel.front() == '/' || rel.back() == '/' ||
                rel.find('\\') != std::string::npos || rel.find('\0') != std::string::npos) {
                return false;
            }
            fs::path rel_p(rel);
            if (rel_p.is_absolute()) return false;
            for (const auto& part : rel_p) {
                if (part == "..") return false;
            }
            // Confine the path lexically, without resolving the shard file itself: in a HuggingFace Hub
            // snapshot the shard is a symlink (snapshots/<rev>/*.safetensors -> ../../blobs/<sha>)
            // that points outside the model directory.
            fs::path cand = (base_canon / rel_p).lexically_normal();
            fs::path rel_chk = cand.lexically_relative(base_canon);
            if (rel_chk.empty() || rel_chk == "." || *rel_chk.begin() == ".." ||
                cand.filename().empty() || cand.filename() == ".") {
                return false;
            }
            safe_paths[i] = cand.string();
        }

        std::vector<std::unique_ptr<RawShard>> opened(files.size());
        std::atomic<size_t> next_i{0};
        std::atomic<bool> ok{true};
        int n_thr = std::min<int>(4, static_cast<int>(files.size()));
        std::vector<std::thread> ths;
        ths.reserve(static_cast<size_t>(n_thr));
        {
            ThreadJoinGuard join_guard{ths, ok, false};
            for (int ti = 0; ti < n_thr; ++ti) {
                ths.emplace_back([&]() {
                    try {
                        while (ok.load(std::memory_order_relaxed)) {
                            size_t i = next_i.fetch_add(1);
                            if (i >= files.size()) break;
                            auto sh = std::make_unique<RawShard>();
                            if (!sh->open_file(safe_paths[i])) {
                                ok.store(false, std::memory_order_relaxed);
                                break;
                            }
                            opened[i] = std::move(sh);
                        }
                    } catch (...) {
                        ok.store(false, std::memory_order_relaxed);
                    }
                });
            }
            for (auto& th : ths) th.join();
            ths.clear();
            join_guard.dismiss();
        }
        if (!ok.load()) return false;
        for (size_t i = 0; i < files.size(); ++i) {
            shards.emplace(files[i], std::move(opened[i]));
        }
        return true;
    }

    const RawShard* get(const std::string& fname) const {
        auto it = shards.find(fname);
        return (it == shards.end()) ? nullptr : it->second.get();
    }
};

inline float read_scalar(const uint8_t* p, DType dt, size_t idx) {
    if (dt == DType::F16) {
        __fp16 h;
        std::memcpy(&h, p + idx * 2u, 2);
        return static_cast<float>(h);
    } else if (dt == DType::BF16) {
        uint16_t raw = 0;
        std::memcpy(&raw, p + idx * 2u, 2);
        uint32_t u = static_cast<uint32_t>(raw) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, 4);
        return f;
    } else {
        float f = 0.0f;
        std::memcpy(&f, p + idx * 4u, 4);
        return f;
    }
}

inline uint16_t f32_to_f16_bits(float v) {
    __fp16 h = static_cast<__fp16>(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, 2);
    return bits;
}

inline float f16_bits_to_f32(uint16_t bits) {
    __fp16 h;
    std::memcpy(&h, &bits, 2);
    return static_cast<float>(h);
}

inline float sanitize_scale_f32(float v) {
    if (std::isnan(v) || v < 1e-6f) return 1e-6f;
    if (v > 65504.0f) return 65504.0f;
    return v;
}

inline uint16_t scale_to_f16_bits(float v) {
    return f32_to_f16_bits(sanitize_scale_f32(v));
}

inline float f16_bits_to_scale(uint16_t bits) {
    return sanitize_scale_f32(f16_bits_to_f32(bits));
}

// Pointers into the mmapped shards for one weight matrix. No FP32 copy of the matrix is made.
struct RawWeightRef {
    bool is_q4 = false;
    DType w_dtype = DType::UNKNOWN;
    DType s_dtype = DType::UNKNOWN;
    DType b_dtype = DType::UNKNOWN;
    const uint8_t* w_ptr = nullptr;
    const uint8_t* s_ptr = nullptr;
    const uint8_t* b_ptr = nullptr;
    uint32_t O = 0;
    uint32_t K = 0;
    uint32_t groups_per_row = 0;
    uint32_t gsize = 0;
    uint32_t bytes_per_row = 0;
};

bool resolve_weight_ref(const ShardPool& pool,
                        const std::unordered_map<std::string, std::string>& wmap,
                        const std::string& key_prefix,
                        uint32_t exp_O, uint32_t exp_K,
                        RawWeightRef& out) {
    out = RawWeightRef{};
    auto wit = wmap.find(key_prefix + ".weight");
    if (wit == wmap.end()) return false;
    const RawShard* wsh = pool.get(wit->second);
    if (!wsh) return false;
    auto wmit = wsh->metas.find(key_prefix + ".weight");
    if (wmit == wsh->metas.end()) return false;
    const RawTensorMeta& wm = wmit->second;
    if (wm.shape.size() != 2 || wm.shape[0] != static_cast<int64_t>(exp_O)) return false;

    out.O = exp_O;
    out.K = exp_K;
    out.w_dtype = wm.dtype;
    out.w_ptr = reinterpret_cast<const uint8_t*>(wsh->ptr) + wm.data_off;

    auto is_float_dtype = [](DType dt) {
        return dt == DType::F16 || dt == DType::BF16 || dt == DType::F32;
    };

    if (wm.dtype == DType::U32) {
        // MLX 4-bit packing stores 8 nibbles per uint32, so shape[1] must equal exp_K / 8.
        if ((exp_K % 8u) != 0u || wm.shape[1] != static_cast<int64_t>(exp_K / 8u)) return false;
        const size_t exp_w_bytes = static_cast<size_t>(exp_O) * (exp_K >> 1);
        if (wm.nbytes != exp_w_bytes) return false;

        auto sit = wmap.find(key_prefix + ".scales");
        auto bit = wmap.find(key_prefix + ".biases");
        if (sit == wmap.end() || bit == wmap.end()) return false;
        const RawShard* ssh = pool.get(sit->second);
        const RawShard* bsh = pool.get(bit->second);
        if (!ssh || !bsh) return false;
        auto smit = ssh->metas.find(key_prefix + ".scales");
        auto bmit = bsh->metas.find(key_prefix + ".biases");
        if (smit == ssh->metas.end() || bmit == bsh->metas.end()) return false;
        const RawTensorMeta& sm = smit->second;
        const RawTensorMeta& bm = bmit->second;
        if (sm.shape.size() != 2 || sm.shape[0] != static_cast<int64_t>(exp_O) ||
            sm.shape[1] <= 0 || sm.shape[1] > static_cast<int64_t>(exp_K)) return false;
        if (bm.shape != sm.shape) return false;
        if (!is_float_dtype(sm.dtype) || !is_float_dtype(bm.dtype)) return false;

        out.is_q4 = true;
        out.s_dtype = sm.dtype;
        out.b_dtype = bm.dtype;
        out.s_ptr = reinterpret_cast<const uint8_t*>(ssh->ptr) + sm.data_off;
        out.b_ptr = reinterpret_cast<const uint8_t*>(bsh->ptr) + bm.data_off;
        out.groups_per_row = static_cast<uint32_t>(sm.shape[1]);
        out.gsize = exp_K / out.groups_per_row;
        out.bytes_per_row = exp_K >> 1;
        const size_t n_groups = static_cast<size_t>(exp_O) * out.groups_per_row;
        if (sm.nbytes < n_groups * dtype_size(sm.dtype)) return false;
        if (bm.nbytes < n_groups * dtype_size(bm.dtype)) return false;
        return (out.gsize > 0 && (out.gsize & 1u) == 0u && out.groups_per_row * out.gsize == exp_K);
    }
    if (!is_float_dtype(wm.dtype)) return false;
    if (wm.shape[1] != static_cast<int64_t>(exp_K)) return false;
    return wm.nbytes == static_cast<size_t>(exp_O) * exp_K * dtype_size(wm.dtype);
}

// Per-worker scratch, reused across layers. row_f32 and row_f16 hold one row: 20 KB and 10 KB for K=5120.
struct WorkerScratch {
    std::vector<float> row_f32;
    std::vector<__fp16> row_f16;
    std::vector<float> aw1, s1, aw2, s2, tmp_med;
    std::vector<uint16_t> inv1_f16;
    std::vector<uint8_t> d_i4, o_i4;
    std::vector<uint16_t> s_f16;
    std::vector<uint16_t> z_sub, z_hid;
    std::vector<float> lm_samples;
    std::vector<double> lm_pref, lm_pref2;
    BlobWriter bw;
};

// Pass 1: accumulates the per-column maximum |w| of a matrix into aw[K], reading the 4-bit data in place.
void accumulate_col_amax(const RawWeightRef& w, float* aw) {
    if (w.is_q4 && (w.gsize & 31u) == 0u) {
#if defined(__aarch64__) || defined(__ARM_NEON)
        const uint8x16_t v0f = vdupq_n_u8(0x0Fu);
        const uint32_t bytes_per_g = w.gsize >> 1;
        for (uint32_t r = 0; r < w.O; ++r) {
            const uint8_t* wr = w.w_ptr + static_cast<size_t>(r) * w.bytes_per_row;
            const size_t s_row = static_cast<size_t>(r) * w.groups_per_row;
            for (uint32_t g = 0; g < w.groups_per_row; ++g) {
                float sc = read_scalar(w.s_ptr, w.s_dtype, s_row + g);
                float bi = read_scalar(w.b_ptr, w.b_dtype, s_row + g);
                float32x4_t vsc = vdupq_n_f32(sc);
                float32x4_t vbi = vdupq_n_f32(bi);
                const uint8_t* gb = wr + static_cast<size_t>(g) * bytes_per_g;
                float* ag = aw + static_cast<size_t>(g) * w.gsize;
                for (uint32_t off = 0; off < w.gsize; off += 32u) {
                    uint8x16_t raw = vld1q_u8(gb + (off >> 1));
                    uint8x16_t lo_n = vandq_u8(raw, v0f);
                    uint8x16_t hi_n = vshrq_n_u8(raw, 4);
                    uint8x16_t n0_15  = vzip1q_u8(lo_n, hi_n);
                    uint8x16_t n16_31 = vzip2q_u8(lo_n, hi_n);

                    uint16x8_t u0 = vmovl_u8(vget_low_u8(n0_15));
                    uint16x8_t u1 = vmovl_u8(vget_high_u8(n0_15));
                    uint16x8_t u2 = vmovl_u8(vget_low_u8(n16_31));
                    uint16x8_t u3 = vmovl_u8(vget_high_u8(n16_31));

                    float32x4_t f0 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u0))),  vsc);
                    float32x4_t f1 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_high_u16(u0))), vsc);
                    float32x4_t f2 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u1))),  vsc);
                    float32x4_t f3 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_high_u16(u1))), vsc);
                    float32x4_t f4 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u2))),  vsc);
                    float32x4_t f5 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_high_u16(u2))), vsc);
                    float32x4_t f6 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u3))),  vsc);
                    float32x4_t f7 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_high_u16(u3))), vsc);

                    float* a = ag + off;
                    vst1q_f32(a +  0u, vmaxq_f32(vld1q_f32(a +  0u), vabsq_f32(f0)));
                    vst1q_f32(a +  4u, vmaxq_f32(vld1q_f32(a +  4u), vabsq_f32(f1)));
                    vst1q_f32(a +  8u, vmaxq_f32(vld1q_f32(a +  8u), vabsq_f32(f2)));
                    vst1q_f32(a + 12u, vmaxq_f32(vld1q_f32(a + 12u), vabsq_f32(f3)));
                    vst1q_f32(a + 16u, vmaxq_f32(vld1q_f32(a + 16u), vabsq_f32(f4)));
                    vst1q_f32(a + 20u, vmaxq_f32(vld1q_f32(a + 20u), vabsq_f32(f5)));
                    vst1q_f32(a + 24u, vmaxq_f32(vld1q_f32(a + 24u), vabsq_f32(f6)));
                    vst1q_f32(a + 28u, vmaxq_f32(vld1q_f32(a + 28u), vabsq_f32(f7)));
                }
            }
        }
        return;
#endif
    }
    if (w.is_q4) {
        for (uint32_t r = 0; r < w.O; ++r) {
            const uint8_t* wr = w.w_ptr + static_cast<size_t>(r) * w.bytes_per_row;
            const size_t s_row = static_cast<size_t>(r) * w.groups_per_row;
            for (uint32_t g = 0; g < w.groups_per_row; ++g) {
                float sc = read_scalar(w.s_ptr, w.s_dtype, s_row + g);
                float bi = read_scalar(w.b_ptr, w.b_dtype, s_row + g);
                uint32_t k0 = g * w.gsize;
                for (uint32_t j = 0; j < w.gsize; j += 2u) {
                    uint8_t b = wr[(k0 + j) >> 1];
                    float v0 = static_cast<float>(b & 0xFu) * sc + bi;
                    aw[k0 + j] = std::max(aw[k0 + j], std::fabs(v0));
                    if (j + 1u < w.gsize) {
                        float v1 = static_cast<float>(b >> 4) * sc + bi;
                        aw[k0 + j + 1u] = std::max(aw[k0 + j + 1u], std::fabs(v1));
                    }
                }
            }
        }
    } else {
        for (uint32_t r = 0; r < w.O; ++r) {
            size_t base = static_cast<size_t>(r) * w.K;
            for (uint32_t k = 0; k < w.K; ++k) {
                aw[k] = std::max(aw[k], std::fabs(read_scalar(w.w_ptr, w.w_dtype, base + k)));
            }
        }
    }
}

// Pass 2: dequantizes columns [col0, col0+K) of row `r` into `dst[K]`, scaled, and returns its min, max, mean and RMS.
inline void dequant_row_slice_scaled(const RawWeightRef& w, uint32_t r, uint32_t col0, uint32_t K,
                                     const float* col_scale, float row_scale,
                                     float* dst, float& out_min, float& out_max,
                                     float& out_mean, float& out_rms) {
    if (K == 0u) {
        out_min = out_max = out_mean = out_rms = 0.0f;
        return;
    }
    if (w.is_q4 && (col0 % w.gsize) == 0u && (K % w.gsize) == 0u && (w.gsize & 31u) == 0u) {
#if defined(__aarch64__) || defined(__ARM_NEON)
        const uint8x16_t v0f = vdupq_n_u8(0x0Fu);
        const uint32_t g0 = col0 / w.gsize;
        const uint32_t ng = K / w.gsize;
        const uint32_t bytes_per_g = w.gsize >> 1;
        const uint8_t* wr = w.w_ptr + static_cast<size_t>(r) * w.bytes_per_row + static_cast<size_t>(g0) * bytes_per_g;
        const size_t s_base = static_cast<size_t>(r) * w.groups_per_row + g0;
        const float* cs_base = col_scale ? (col_scale + col0) : nullptr;

        float32x4_t vmn = vdupq_n_f32(1e38f);
        float32x4_t vmx = vdupq_n_f32(-1e38f);
        float32x4_t vsum0 = vdupq_n_f32(0.0f), vsum1 = vdupq_n_f32(0.0f);
        float32x4_t vsq0  = vdupq_n_f32(0.0f), vsq1  = vdupq_n_f32(0.0f);

        for (uint32_t gi = 0; gi < ng; ++gi) {
            float sc = read_scalar(w.s_ptr, w.s_dtype, s_base + gi) * row_scale;
            float bi = read_scalar(w.b_ptr, w.b_dtype, s_base + gi) * row_scale;
            float32x4_t vsc = vdupq_n_f32(sc);
            float32x4_t vbi = vdupq_n_f32(bi);
            const uint8_t* gb = wr + static_cast<size_t>(gi) * bytes_per_g;
            float* dg = dst + static_cast<size_t>(gi) * w.gsize;
            const float* cg = cs_base ? (cs_base + static_cast<size_t>(gi) * w.gsize) : nullptr;

            for (uint32_t off = 0; off < w.gsize; off += 32u) {
                uint8x16_t raw = vld1q_u8(gb + (off >> 1));
                uint8x16_t lo_n = vandq_u8(raw, v0f);
                uint8x16_t hi_n = vshrq_n_u8(raw, 4);
                uint8x16_t n0_15  = vzip1q_u8(lo_n, hi_n);
                uint8x16_t n16_31 = vzip2q_u8(lo_n, hi_n);

                uint16x8_t u0 = vmovl_u8(vget_low_u8(n0_15));
                uint16x8_t u1 = vmovl_u8(vget_high_u8(n0_15));
                uint16x8_t u2 = vmovl_u8(vget_low_u8(n16_31));
                uint16x8_t u3 = vmovl_u8(vget_high_u8(n16_31));

                float32x4_t f0 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u0))),  vsc);
                float32x4_t f1 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_high_u16(u0))), vsc);
                float32x4_t f2 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u1))),  vsc);
                float32x4_t f3 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_high_u16(u1))), vsc);
                float32x4_t f4 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u2))),  vsc);
                float32x4_t f5 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_high_u16(u2))), vsc);
                float32x4_t f6 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_low_u16(u3))),  vsc);
                float32x4_t f7 = vfmaq_f32(vbi, vcvtq_f32_u32(vmovl_u16(vget_high_u16(u3))), vsc);

                if (cg) {
                    const float* c = cg + off;
                    f0 = vmulq_f32(f0, vld1q_f32(c +  0u));
                    f1 = vmulq_f32(f1, vld1q_f32(c +  4u));
                    f2 = vmulq_f32(f2, vld1q_f32(c +  8u));
                    f3 = vmulq_f32(f3, vld1q_f32(c + 12u));
                    f4 = vmulq_f32(f4, vld1q_f32(c + 16u));
                    f5 = vmulq_f32(f5, vld1q_f32(c + 20u));
                    f6 = vmulq_f32(f6, vld1q_f32(c + 24u));
                    f7 = vmulq_f32(f7, vld1q_f32(c + 28u));
                }

                float* d = dg + off;
                vst1q_f32(d +  0u, f0); vst1q_f32(d +  4u, f1);
                vst1q_f32(d +  8u, f2); vst1q_f32(d + 12u, f3);
                vst1q_f32(d + 16u, f4); vst1q_f32(d + 20u, f5);
                vst1q_f32(d + 24u, f6); vst1q_f32(d + 28u, f7);

                vsum0 = vaddq_f32(vsum0, vaddq_f32(vaddq_f32(f0, f1), vaddq_f32(f2, f3)));
                vsum1 = vaddq_f32(vsum1, vaddq_f32(vaddq_f32(f4, f5), vaddq_f32(f6, f7)));
                vsq0  = vfmaq_f32(vsq0, f0, f0); vsq1 = vfmaq_f32(vsq1, f1, f1);
                vsq0  = vfmaq_f32(vsq0, f2, f2); vsq1 = vfmaq_f32(vsq1, f3, f3);
                vsq0  = vfmaq_f32(vsq0, f4, f4); vsq1 = vfmaq_f32(vsq1, f5, f5);
                vsq0  = vfmaq_f32(vsq0, f6, f6); vsq1 = vfmaq_f32(vsq1, f7, f7);

                float32x4_t mn01 = vminq_f32(vminq_f32(f0, f1), vminq_f32(f2, f3));
                float32x4_t mn23 = vminq_f32(vminq_f32(f4, f5), vminq_f32(f6, f7));
                float32x4_t mx01 = vmaxq_f32(vmaxq_f32(f0, f1), vmaxq_f32(f2, f3));
                float32x4_t mx23 = vmaxq_f32(vmaxq_f32(f4, f5), vmaxq_f32(f6, f7));
                vmn = vminq_f32(vmn, vminq_f32(mn01, mn23));
                vmx = vmaxq_f32(vmx, vmaxq_f32(mx01, mx23));
            }
        }
        out_min  = vminvq_f32(vmn);
        out_max  = vmaxvq_f32(vmx);
        const float inv_k = 1.0f / static_cast<float>(K);
        out_mean = vaddvq_f32(vaddq_f32(vsum0, vsum1)) * inv_k;
        out_rms  = std::sqrt(std::max(0.0f, vaddvq_f32(vaddq_f32(vsq0, vsq1)) * inv_k));
        return;
#endif
    }

    float mn = 1e38f, mx = -1e38f;
    double sum = 0.0, sum_sq = 0.0;
    if (w.is_q4) {
        const uint8_t* wr = w.w_ptr + static_cast<size_t>(r) * w.bytes_per_row;
        const size_t s_row = static_cast<size_t>(r) * w.groups_per_row;
        for (uint32_t k = 0; k < K; ++k) {
            uint32_t ck = col0 + k;
            uint32_t g = ck / w.gsize;
            float sc = read_scalar(w.s_ptr, w.s_dtype, s_row + g);
            float bi = read_scalar(w.b_ptr, w.b_dtype, s_row + g);
            uint8_t b = wr[ck >> 1];
            uint32_t q = (ck & 1u) ? (b >> 4) : (b & 0xFu);
            float v = (static_cast<float>(q) * sc + bi) * row_scale;
            if (col_scale) v *= col_scale[ck];
            dst[k] = v;
            sum += static_cast<double>(v);
            sum_sq += static_cast<double>(v) * static_cast<double>(v);
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
    } else {
        size_t base = static_cast<size_t>(r) * w.K + col0;
        for (uint32_t k = 0; k < K; ++k) {
            float v = read_scalar(w.w_ptr, w.w_dtype, base + k) * row_scale;
            if (col_scale) v *= col_scale[col0 + k];
            dst[k] = v;
            sum += static_cast<double>(v);
            sum_sq += static_cast<double>(v) * static_cast<double>(v);
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
    }
    out_min = mn;
    out_max = mx;
    out_mean = static_cast<float>(sum / static_cast<double>(K));
    out_rms  = static_cast<float>(std::sqrt(std::max(0.0, sum_sq / static_cast<double>(K))));
}

// ---------------------------------------------------------------------------
// Row normalization from FP32 to FP16 in [-1.0, +1.0] (10 KB for K=5120) and the FP16 error evaluators
// ---------------------------------------------------------------------------
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && defined(__ARM_FEATURE_FP16_FML)
inline void build_norm_f16(const float* wr, uint32_t K, float inv_amax, __fp16* dst) {
    float32x4_t vinv = vdupq_n_f32(inv_amax);
    uint32_t k = 0;
    for (; k + 8u <= K; k += 8u) {
        float32x4_t w0 = vmulq_f32(vld1q_f32(wr + k), vinv);
        float32x4_t w1 = vmulq_f32(vld1q_f32(wr + k + 4u), vinv);
        float16x8_t h = vcvt_high_f16_f32(vcvt_f16_f32(w0), w1);
        vst1q_f16(dst + k, h);
    }
    for (; k < K; ++k) {
        dst[k] = static_cast<__fp16>(wr[k] * inv_amax);
    }
}

// Squared int4 error of a normalized FP16 row for two (scale, zero point) candidates; FMLAL accumulates in FP32.
inline void eval_hf4_err_2p_f16(const __fp16* rn, uint32_t K,
                                float sc0, float ratio0, float zp0,
                                float sc1, float ratio1, float zp1,
                                float& e0, float& e1) {
    float16x8_t vr0 = vdupq_n_f16(static_cast<float16_t>(ratio0));
    float16x8_t vr1 = vdupq_n_f16(static_cast<float16_t>(ratio1));
    float16x8_t vlo0 = vdupq_n_f16(static_cast<float16_t>(-8.0f - zp0));
    float16x8_t vhi0 = vdupq_n_f16(static_cast<float16_t>( 7.0f - zp0));
    float16x8_t vlo1 = vdupq_n_f16(static_cast<float16_t>(-8.0f - zp1));
    float16x8_t vhi1 = vdupq_n_f16(static_cast<float16_t>( 7.0f - zp1));
    float32x4_t a0l = vdupq_n_f32(0.0f), a0h = vdupq_n_f32(0.0f);
    float32x4_t a1l = vdupq_n_f32(0.0f), a1h = vdupq_n_f32(0.0f);
    uint32_t k = 0;
    for (; k + 8u <= K; k += 8u) {
        float16x8_t x = vld1q_f16(rn + k);
        float16x8_t wn0 = vmulq_f16(x, vr0);
        float16x8_t wn1 = vmulq_f16(x, vr1);
        float16x8_t q0 = vminq_f16(vmaxq_f16(vrndnq_f16(wn0), vlo0), vhi0);
        float16x8_t q1 = vminq_f16(vmaxq_f16(vrndnq_f16(wn1), vlo1), vhi1);
        float16x8_t d0 = vsubq_f16(wn0, q0);
        float16x8_t d1 = vsubq_f16(wn1, q1);
        a0l = vfmlalq_low_f16(a0l, d0, d0);
        a0h = vfmlalq_high_f16(a0h, d0, d0);
        a1l = vfmlalq_low_f16(a1l, d1, d1);
        a1h = vfmlalq_high_f16(a1h, d1, d1);
    }
    float s0 = vaddvq_f32(vaddq_f32(a0l, a0h));
    float s1 = vaddvq_f32(vaddq_f32(a1l, a1h));
    for (; k < K; ++k) {
        float x = static_cast<float>(rn[k]);
        float wn0 = x * ratio0, wn1 = x * ratio1;
        float d0 = wn0 - std::clamp(std::nearbyintf(wn0), -8.0f - zp0, 7.0f - zp0);
        float d1 = wn1 - std::clamp(std::nearbyintf(wn1), -8.0f - zp1, 7.0f - zp1);
        s0 += d0 * d0;
        s1 += d1 * d1;
    }
    e0 = s0 * (sc0 * sc0);
    e1 = s1 * (sc1 * sc1);
}

// The same for one scale and three zero points in one pass.
inline void eval_hf4_err_3zp_f16(const __fp16* rn, uint32_t K, float sc, float ratio,
                                 float z0, float z1, float z2, float& e0, float& e1, float& e2) {
    float16x8_t vr = vdupq_n_f16(static_cast<float16_t>(ratio));
    float16x8_t vlo0 = vdupq_n_f16(static_cast<float16_t>(-8.0f - z0));
    float16x8_t vhi0 = vdupq_n_f16(static_cast<float16_t>( 7.0f - z0));
    float16x8_t vlo1 = vdupq_n_f16(static_cast<float16_t>(-8.0f - z1));
    float16x8_t vhi1 = vdupq_n_f16(static_cast<float16_t>( 7.0f - z1));
    float16x8_t vlo2 = vdupq_n_f16(static_cast<float16_t>(-8.0f - z2));
    float16x8_t vhi2 = vdupq_n_f16(static_cast<float16_t>( 7.0f - z2));
    float32x4_t a0l = vdupq_n_f32(0.0f), a0h = vdupq_n_f32(0.0f);
    float32x4_t a1l = vdupq_n_f32(0.0f), a1h = vdupq_n_f32(0.0f);
    float32x4_t a2l = vdupq_n_f32(0.0f), a2h = vdupq_n_f32(0.0f);
    uint32_t k = 0;
    for (; k + 8u <= K; k += 8u) {
        float16x8_t wn = vmulq_f16(vld1q_f16(rn + k), vr);
        float16x8_t r = vrndnq_f16(wn);
        float16x8_t d0 = vsubq_f16(wn, vminq_f16(vmaxq_f16(r, vlo0), vhi0));
        float16x8_t d1 = vsubq_f16(wn, vminq_f16(vmaxq_f16(r, vlo1), vhi1));
        float16x8_t d2 = vsubq_f16(wn, vminq_f16(vmaxq_f16(r, vlo2), vhi2));
        a0l = vfmlalq_low_f16(a0l, d0, d0); a0h = vfmlalq_high_f16(a0h, d0, d0);
        a1l = vfmlalq_low_f16(a1l, d1, d1); a1h = vfmlalq_high_f16(a1h, d1, d1);
        a2l = vfmlalq_low_f16(a2l, d2, d2); a2h = vfmlalq_high_f16(a2h, d2, d2);
    }
    float s0 = vaddvq_f32(vaddq_f32(a0l, a0h));
    float s1 = vaddvq_f32(vaddq_f32(a1l, a1h));
    float s2 = vaddvq_f32(vaddq_f32(a2l, a2h));
    for (; k < K; ++k) {
        float wn = static_cast<float>(rn[k]) * ratio;
        float r = std::nearbyintf(wn);
        float d0 = wn - std::clamp(r, -8.0f - z0, 7.0f - z0);
        float d1 = wn - std::clamp(r, -8.0f - z1, 7.0f - z1);
        float d2 = wn - std::clamp(r, -8.0f - z2, 7.0f - z2);
        s0 += d0 * d0; s1 += d1 * d1; s2 += d2 * d2;
    }
    float sc2 = sc * sc;
    e0 = s0 * sc2;
    e1 = s1 * sc2;
    e2 = s2 * sc2;
}
#endif

// FP32 fallback for one zero point: q - zp = clamp(round(w * inv_sc), -8 - zp, 7 - zp).
inline float eval_hf4_err_1zp_f32(const float* wr, uint32_t K, float sc, float inv_sc, float zp) {
    float qlo = -8.0f - zp;
    float qhi =  7.0f - zp;
#if defined(__aarch64__) || defined(__ARM_NEON)
    float32x4_t vsc = vdupq_n_f32(sc);
    float32x4_t vinv = vdupq_n_f32(inv_sc);
    float32x4_t vqlo = vdupq_n_f32(qlo);
    float32x4_t vqhi = vdupq_n_f32(qhi);
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    uint32_t k = 0;
    for (; k + 8u <= K; k += 8u) {
        float32x4_t w0 = vld1q_f32(wr + k);
        float32x4_t w1 = vld1q_f32(wr + k + 4u);
        float32x4_t q0 = vminq_f32(vmaxq_f32(vrndnq_f32(vmulq_f32(w0, vinv)), vqlo), vqhi);
        float32x4_t q1 = vminq_f32(vmaxq_f32(vrndnq_f32(vmulq_f32(w1, vinv)), vqlo), vqhi);
        float32x4_t d0 = vfmsq_f32(w0, q0, vsc);
        float32x4_t d1 = vfmsq_f32(w1, q1, vsc);
        acc0 = vfmaq_f32(acc0, d0, d0);
        acc1 = vfmaq_f32(acc1, d1, d1);
    }
    float err = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; k < K; ++k) {
        float q = std::clamp(std::nearbyintf(wr[k] * inv_sc), qlo, qhi);
        float d = wr[k] - q * sc;
        err += d * d;
    }
    return err;
#else
    float err = 0.0f;
    for (uint32_t k = 0; k < K; ++k) {
        float q = std::clamp(std::nearbyintf(wr[k] * inv_sc), qlo, qhi);
        float d = wr[k] - q * sc;
        err += d * d;
    }
    return err;
#endif
}

inline void eval_hf4_err_3zp_f32(const float* wr, uint32_t K, float sc, float inv_sc,
                                 float z0, float z1, float z2, float& e0, float& e1, float& e2) {
    float lo0 = -8.0f - z0, hi0 = 7.0f - z0;
    float lo1 = -8.0f - z1, hi1 = 7.0f - z1;
    float lo2 = -8.0f - z2, hi2 = 7.0f - z2;
#if defined(__aarch64__) || defined(__ARM_NEON)
    float32x4_t vsc = vdupq_n_f32(sc);
    float32x4_t vinv = vdupq_n_f32(inv_sc);
    float32x4_t vlo0 = vdupq_n_f32(lo0), vhi0 = vdupq_n_f32(hi0);
    float32x4_t vlo1 = vdupq_n_f32(lo1), vhi1 = vdupq_n_f32(hi1);
    float32x4_t vlo2 = vdupq_n_f32(lo2), vhi2 = vdupq_n_f32(hi2);
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f);
    uint32_t k = 0;
    for (; k + 4u <= K; k += 4u) {
        float32x4_t w = vld1q_f32(wr + k);
        float32x4_t r = vrndnq_f32(vmulq_f32(w, vinv));
        float32x4_t d0 = vfmsq_f32(w, vminq_f32(vmaxq_f32(r, vlo0), vhi0), vsc);
        float32x4_t d1 = vfmsq_f32(w, vminq_f32(vmaxq_f32(r, vlo1), vhi1), vsc);
        float32x4_t d2 = vfmsq_f32(w, vminq_f32(vmaxq_f32(r, vlo2), vhi2), vsc);
        a0 = vfmaq_f32(a0, d0, d0);
        a1 = vfmaq_f32(a1, d1, d1);
        a2 = vfmaq_f32(a2, d2, d2);
    }
    e0 = vaddvq_f32(a0); e1 = vaddvq_f32(a1); e2 = vaddvq_f32(a2);
    for (; k < K; ++k) {
        float r = std::nearbyintf(wr[k] * inv_sc);
        float d0 = wr[k] - std::clamp(r, lo0, hi0) * sc;
        float d1 = wr[k] - std::clamp(r, lo1, hi1) * sc;
        float d2 = wr[k] - std::clamp(r, lo2, hi2) * sc;
        e0 += d0 * d0; e1 += d1 * d1; e2 += d2 * d2;
    }
#else
    e0 = e1 = e2 = 0.0f;
    for (uint32_t k = 0; k < K; ++k) {
        float r = std::nearbyintf(wr[k] * inv_sc);
        float d0 = wr[k] - std::clamp(r, lo0, hi0) * sc;
        float d1 = wr[k] - std::clamp(r, lo1, hi1) * sc;
        float d2 = wr[k] - std::clamp(r, lo2, hi2) * sc;
        e0 += d0 * d0; e1 += d1 * d1; e2 += d2 * d2;
    }
#endif
}

// Packs 16 weights into 8 bytes of int4 nibbles per iteration, low nibble first.
inline void pack_int4_row_neon(const float* wr, uint32_t K, float inv_sc, float fzp, uint8_t* dst) {
#if defined(__aarch64__) || defined(__ARM_NEON)
    float32x4_t vinv = vdupq_n_f32(inv_sc);
    float32x4_t vzp = vdupq_n_f32(fzp);
    float32x4_t vlo = vdupq_n_f32(-8.0f), vhi = vdupq_n_f32(7.0f);
    uint8x16_t v0f = vdupq_n_u8(0x0Fu);
    uint32_t k = 0;
    for (; k + 16u <= K; k += 16u) {
        int32x4_t q0 = vcvtq_s32_f32(vminq_f32(vmaxq_f32(vaddq_f32(vrndnq_f32(vmulq_f32(vld1q_f32(wr + k +  0u), vinv)), vzp), vlo), vhi));
        int32x4_t q1 = vcvtq_s32_f32(vminq_f32(vmaxq_f32(vaddq_f32(vrndnq_f32(vmulq_f32(vld1q_f32(wr + k +  4u), vinv)), vzp), vlo), vhi));
        int32x4_t q2 = vcvtq_s32_f32(vminq_f32(vmaxq_f32(vaddq_f32(vrndnq_f32(vmulq_f32(vld1q_f32(wr + k +  8u), vinv)), vzp), vlo), vhi));
        int32x4_t q3 = vcvtq_s32_f32(vminq_f32(vmaxq_f32(vaddq_f32(vrndnq_f32(vmulq_f32(vld1q_f32(wr + k + 12u), vinv)), vzp), vlo), vhi));
        int16x8_t s01 = vcombine_s16(vmovn_s32(q0), vmovn_s32(q1));
        int16x8_t s23 = vcombine_s16(vmovn_s32(q2), vmovn_s32(q3));
        uint8x16_t nib = vandq_u8(vreinterpretq_u8_s8(vcombine_s8(vmovn_s16(s01), vmovn_s16(s23))), v0f);
        uint8x8_t even = vuzp1_u8(vget_low_u8(nib), vget_high_u8(nib));
        uint8x8_t odd  = vuzp2_u8(vget_low_u8(nib), vget_high_u8(nib));
        vst1_u8(dst + (k >> 1), vorr_u8(even, vshl_n_u8(odd, 4)));
    }
    for (; k < K; k += 2u) {
        int q0 = static_cast<int>(std::clamp(std::nearbyintf(wr[k] * inv_sc) + fzp, -8.0f, 7.0f));
        int q1 = (k + 1u < K) ? static_cast<int>(std::clamp(std::nearbyintf(wr[k + 1u] * inv_sc) + fzp, -8.0f, 7.0f)) : 0;
        dst[k >> 1] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
    }
#else
    for (uint32_t k = 0; k < K; k += 2u) {
        int q0 = static_cast<int>(std::clamp(std::nearbyintf(wr[k] * inv_sc) + fzp, -8.0f, 7.0f));
        int q1 = (k + 1u < K) ? static_cast<int>(std::clamp(std::nearbyintf(wr[k + 1u] * inv_sc) + fzp, -8.0f, 7.0f)) : 0;
        dst[k >> 1] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
    }
#endif
}

// Quantizes an [O, K] slice row by row to hf4: asymmetric int4 with an FP16 scale and an int4 zero point per row.
// The representable range [(-8-zp)*sc, (7-zp)*sc] always contains 0. With mse_clip, the scale is searched over
// candidates anchored on the row RMS and on the row range.
void quantize_slice_hf4_asym(const RawWeightRef& wref, uint32_t row0, uint32_t O,
                             uint32_t col0, uint32_t K,
                             const float* col_scale, const float* inv_row_scale,
                             bool mse_clip, WorkerScratch& ws) {
    ws.d_i4.resize(static_cast<size_t>(O) * (K / 2u));
    ws.o_i4.assign((O + 1u) / 2u, 0u);
    ws.s_f16.resize(O);
    ws.row_f32.resize(K);
    ws.row_f16.resize(K);

    float* wr = ws.row_f32.data();
    __fp16* rn = ws.row_f16.data();
    (void)rn;

    for (uint32_t r = 0; r < O; ++r) {
        uint32_t gr = row0 + r;
        float rsc = inv_row_scale ? inv_row_scale[gr] : 1.0f;
        float wmin0 = 0.0f, wmax0 = 0.0f, wmean0 = 0.0f, wrms0 = 0.0f;
        dequant_row_slice_scaled(wref, gr, col0, K, col_scale, rsc, wr, wmin0, wmax0, wmean0, wrms0);

        // [lo_z, hi_z] must contain 0: with zp in [-8, 7], q - zp spans [-8 - zp, 7 - zp], which contains 0.
        const float lo_z = std::min(wmin0, 0.0f);
        const float hi_z = std::max(wmax0, 0.0f);
        const float span_z = hi_z - lo_z;
        const float amax0 = std::max(std::fabs(wmin0), std::fabs(wmax0));

        uint16_t best_sc_h = scale_to_f16_bits(span_z / 15.0f);
        float best_sc = f16_bits_to_scale(best_sc_h);
        int best_zp = static_cast<int>(std::clamp(std::nearbyintf(-lo_z / best_sc) - 8.0f, -8.0f, 7.0f));

        if (mse_clip && span_z > 1e-7f && wrms0 > 1e-7f) {
            float best_err = 1e38f;
            bool built_rn = false;
            auto ensure_rn = [&]() {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && defined(__ARM_FEATURE_FP16_FML)
                if (!built_rn && amax0 > 1e-6f) {
                    build_norm_f16(wr, K, 1.0f / amax0, rn);
                    built_rn = true;
                }
#else
                (void)built_rn;
#endif
            };

            auto eval_cand_3zp = [&](uint16_t sc_h, float sc, int zp_center) {
                int z_mid = std::clamp(zp_center, -7, 6);
                int z_cands[3] = { z_mid - 1, z_mid, z_mid + 1 };
                float errs[3];
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && defined(__ARM_FEATURE_FP16_FML)
                const float ratio = amax0 / sc;
                if (amax0 > 1e-6f && ratio < 64.0f) {
                    ensure_rn();
                    eval_hf4_err_3zp_f16(rn, K, sc, ratio,
                                         static_cast<float>(z_cands[0]),
                                         static_cast<float>(z_cands[1]),
                                         static_cast<float>(z_cands[2]),
                                         errs[0], errs[1], errs[2]);
                } else
#endif
                {
                    eval_hf4_err_3zp_f32(wr, K, sc, 1.0f / sc,
                                         static_cast<float>(z_cands[0]),
                                         static_cast<float>(z_cands[1]),
                                         static_cast<float>(z_cands[2]),
                                         errs[0], errs[1], errs[2]);
                }
                for (int zi = 0; zi < 3; ++zi) {
                    if (errs[zi] < best_err) {
                        best_err = errs[zi];
                        best_sc_h = sc_h;
                        best_sc = sc;
                        best_zp = z_cands[zi];
                    }
                }
            };

            auto pick_zp_center = [&](float sc) -> int {
                if (wmin0 >= 0.0f) return -8;
                if (wmax0 <= 0.0f) return 7;
                // The midpoint of [-8 - zp, 7 - zp] is -0.5 - zp. Place it at the row mean.
                return static_cast<int>(std::clamp(std::nearbyintf(-0.5f - wmean0 / sc), -8.0f, 7.0f));
            };

            const float coarse_scales[8] = {
                wrms0 * 0.28f, wrms0 * 0.33f, wrms0 * 0.38f,
                wrms0 * 0.44f, wrms0 * 0.52f, wrms0 * 0.62f,
                (span_z * 0.80f) / 15.0f, span_z / 15.0f
            };
            uint16_t seen_sch[12] = {};
            int n_seen = 0;
            auto is_new_sch = [&](uint16_t h) -> bool {
                for (int s = 0; s < n_seen; ++s) if (seen_sch[s] == h) return false;
                if (n_seen < 12) seen_sch[n_seen++] = h;
                return true;
            };

            // Stage 1: six scales from the row RMS and two from the zero-inclusive span.
            for (int ci = 0; ci < 8; ++ci) {
                uint16_t sc_h = scale_to_f16_bits(coarse_scales[ci]);
                if (!is_new_sch(sc_h)) continue;
                float sc = f16_bits_to_scale(sc_h);
                eval_cand_3zp(sc_h, sc, pick_zp_center(sc));
            }

            // Stage 2: two scales 8% either side of best_sc, with zero points around best_zp.
            const float fine_scales[2] = { best_sc * 0.92f, best_sc * 1.08f };
            const int fine_zp_c = best_zp;
            for (int fi = 0; fi < 2; ++fi) {
                uint16_t sc_h = scale_to_f16_bits(fine_scales[fi]);
                if (!is_new_sch(sc_h)) continue;
                float sc = f16_bits_to_scale(sc_h);
                eval_cand_3zp(sc_h, sc, fine_zp_c);
            }
            // If the winning zp is not the mean-aligned center for best_sc, evaluate its two neighbors once more.
            if (best_zp != pick_zp_center(best_sc) && best_zp > -8 && best_zp < 7) {
                eval_cand_3zp(best_sc_h, best_sc, best_zp);
            }
        }

        ws.s_f16[r] = best_sc_h;
        uint8_t zp_nib = static_cast<uint8_t>(best_zp & 0xF);
        if ((r & 1u) == 0u) ws.o_i4[r >> 1] = zp_nib;
        else                ws.o_i4[r >> 1] |= static_cast<uint8_t>(zp_nib << 4);

        uint8_t* dst = ws.d_i4.data() + static_cast<size_t>(r) * (K / 2u);
        pack_int4_row_neon(wr, K, 1.0f / best_sc, static_cast<float>(best_zp), dst);
    }
}

// Quantizes an [O, K] slice row by row to lut4: two's-complement uint4 indices and an FP16 scale per row.
void quantize_slice_lut4_sym(const RawWeightRef& wref, uint32_t row0, uint32_t O,
                             uint32_t col0, uint32_t K,
                             const float* col_scale, const float* inv_row_scale,
                             bool mse_clip, WorkerScratch& ws) {
    ws.d_i4.resize(static_cast<size_t>(O) * (K / 2u));
    ws.s_f16.resize(O);
    ws.row_f32.resize(K);
    ws.row_f16.resize(K);

    float* wr = ws.row_f32.data();
    __fp16* rn = ws.row_f16.data();
    (void)rn;

    for (uint32_t r = 0; r < O; ++r) {
        uint32_t gr = row0 + r;
        float rsc = inv_row_scale ? inv_row_scale[gr] : 1.0f;
        float wmin0 = 0.0f, wmax0 = 0.0f, wmean0 = 0.0f, wrms0 = 0.0f;
        dequant_row_slice_scaled(wref, gr, col0, K, col_scale, rsc, wr, wmin0, wmax0, wmean0, wrms0);
        const float amax0 = std::max(std::fabs(wmin0), std::fabs(wmax0));
        // Smallest scale that clips nothing: signed int4 has 8 steps below zero and 7 above.
        const float unclipped_sc = std::max(-wmin0 / 8.0f, wmax0 / 7.0f);

        uint16_t best_sc_h = scale_to_f16_bits(unclipped_sc);
        float best_sc = f16_bits_to_scale(best_sc_h);

        if (mse_clip && amax0 > 1e-6f && wrms0 > 1e-7f) {
            float best_err = 1e38f;
            bool built_rn = false;
            auto ensure_rn = [&]() {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && defined(__ARM_FEATURE_FP16_FML)
                if (!built_rn) {
                    build_norm_f16(wr, K, 1.0f / amax0, rn);
                    built_rn = true;
                }
#else
                (void)built_rn;
#endif
            };

            const float coarse_scales[8] = {
                wrms0 * 0.28f, wrms0 * 0.33f, wrms0 * 0.38f,
                wrms0 * 0.44f, wrms0 * 0.52f, wrms0 * 0.62f,
                unclipped_sc * 0.80f, unclipped_sc
            };

            uint16_t seen_sch[12] = {};
            int n_seen = 0;
            auto is_new_sch = [&](uint16_t h) -> bool {
                for (int s = 0; s < n_seen; ++s) if (seen_sch[s] == h) return false;
                if (n_seen < 12) seen_sch[n_seen++] = h;
                return true;
            };

            auto eval_batch = [&](const float* cands, int n_cands) {
                uint16_t f16_h[8];
                float    f16_s[8];
                int n_f16 = 0;
                for (int i = 0; i < n_cands; ++i) {
                    uint16_t h = scale_to_f16_bits(cands[i]);
                    if (!is_new_sch(h)) continue;
                    float sc = f16_bits_to_scale(h);
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && defined(__ARM_FEATURE_FP16_FML)
                    if ((amax0 / sc) < 64.0f) {
                        f16_h[n_f16] = h;
                        f16_s[n_f16] = sc;
                        ++n_f16;
                        continue;
                    }
#endif
                    float err = eval_hf4_err_1zp_f32(wr, K, sc, 1.0f / sc, 0.0f);
                    if (err < best_err) { best_err = err; best_sc_h = h; best_sc = sc; }
                }
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && defined(__ARM_FEATURE_FP16_FML)
                if (n_f16 > 0) {
                    ensure_rn();
                    int i = 0;
                    for (; i + 1 < n_f16; i += 2) {
                        float e0 = 0.0f, e1 = 0.0f;
                        eval_hf4_err_2p_f16(rn, K, f16_s[i], amax0 / f16_s[i], 0.0f,
                                            f16_s[i + 1], amax0 / f16_s[i + 1], 0.0f, e0, e1);
                        if (e0 < best_err) { best_err = e0; best_sc_h = f16_h[i];     best_sc = f16_s[i]; }
                        if (e1 < best_err) { best_err = e1; best_sc_h = f16_h[i + 1]; best_sc = f16_s[i + 1]; }
                    }
                    if (i < n_f16) {
                        float e0 = eval_hf4_err_1zp_f32(wr, K, f16_s[i], 1.0f / f16_s[i], 0.0f);
                        if (e0 < best_err) { best_err = e0; best_sc_h = f16_h[i]; best_sc = f16_s[i]; }
                    }
                }
#else
                (void)f16_h; (void)f16_s; (void)n_f16;
#endif
            };

            eval_batch(coarse_scales, 8);
            const float fine_scales[2] = { best_sc * 0.92f, best_sc * 1.08f };
            eval_batch(fine_scales, 2);
        }

        ws.s_f16[r] = best_sc_h;
        uint8_t* dst = ws.d_i4.data() + static_cast<size_t>(r) * (K / 2u);
        pack_int4_row_neon(wr, K, 1.0f / best_sc, 0.0f, dst);
    }
}

// ---------------------------------------------------------------------------
// Non-uniform 16-entry FP16 LUT (NF4 and per-linear Lloyd-Max)
// and its 8-wide NEON quantizer (branchless binary search and vqtbl)
// ---------------------------------------------------------------------------
static constexpr float kNf4Raw[16] = {
    -1.0f, -0.6961928f, -0.52507305f, -0.39491749f,
    -0.28444138f, -0.18477343f, -0.09105004f, 0.0f,
     0.0795803f,  0.1609302f,  0.2461123f,  0.33791524f,
     0.44070983f, 0.562617f,   0.72295684f, 1.0f
};

struct Lut16Tables {
    uint16_t lut_f16[16];
    float    lut_f32[16];
    float    mid_f32[15];
    __fp16   mid_h[15];
    uint16_t lv2_f16[8]; // [mid[1], mid[5], mid[9], mid[13], 0, 0, 0, 0]
    uint16_t lv3_f16[8]; // [mid[0], mid[2], mid[4], mid[6], mid[8], mid[10], mid[12], mid[14]]
    float    cmax = 2.86f; // nominal sc / row_rms ratio

    Lut16Tables() { init_from_raw(kNf4Raw, 2.86f); }

    void init_from_raw(const float raw[16], float nominal_cmax) {
        cmax = std::clamp(nominal_cmax, 0.5f, 16.0f);
        for (int i = 0; i < 16; ++i) {
            float v = std::isfinite(raw[i]) ? std::clamp(raw[i], -1.0f, 1.0f) : 0.0f;
            if (std::fabs(v) < 1e-7f) v = 0.0f;
            uint16_t bits = f32_to_f16_bits(v);
            if (bits == 0x8000u) bits = 0x0000u; // -0.0 becomes +0.0: ane_share.mm compares the LUT bytes with memcmp
            lut_f16[i] = bits;
            lut_f32[i] = f16_bits_to_f32(bits);
        }
        uint16_t mid_bits[15];
        for (int i = 0; i < 15; ++i) {
            mid_f32[i] = 0.5f * (lut_f32[i] + lut_f32[i + 1]);
            uint16_t mb = f32_to_f16_bits(mid_f32[i]);
            if (mb == 0x8000u) mb = 0x0000u;
            mid_bits[i] = mb;
            mid_h[i] = static_cast<__fp16>(f16_bits_to_f32(mb));
        }
        lv2_f16[0] = mid_bits[1];  lv2_f16[1] = mid_bits[5];
        lv2_f16[2] = mid_bits[9];  lv2_f16[3] = mid_bits[13];
        lv2_f16[4] = 0u; lv2_f16[5] = 0u; lv2_f16[6] = 0u; lv2_f16[7] = 0u;
        for (int i = 0; i < 8; ++i) lv3_f16[i] = mid_bits[i * 2];
    }
};

const Lut16Tables& nf4_tables() {
    static const Lut16Tables tbl;
    return tbl;
}

// Fits a 16-entry FP16 LUT for one linear by 1D Lloyd-Max over sorted samples with prefix sums,
// O(N log N + I*16 log N). The NF4 table is always one of the candidates.
// ane_share.mm and shaders/ane_mlp.metal load a separate 16-entry FP16 LUT per linear.
void fit_lloyd_max_lut16(const RawWeightRef& wref, uint32_t row0, uint32_t O,
                         uint32_t col0, uint32_t K,
                         const float* col_scale, const float* inv_row_scale,
                         WorkerScratch& ws, Lut16Tables& out_tbl) {
    out_tbl = nf4_tables();
    if (O == 0u || K == 0u) return;

    ws.row_f32.resize(K);
    float* wr = ws.row_f32.data();

    const uint32_t max_rows = std::min<uint32_t>(O, 64u);
    const uint32_t row_step = std::max<uint32_t>(1u, O / max_rows);
    const uint32_t col_step = std::max<uint32_t>(1u, K / 1024u);

    auto& samples = ws.lm_samples;
    samples.clear();
    samples.reserve(static_cast<size_t>(max_rows) * ((K + col_step - 1u) / col_step));

    for (uint32_t r = 0; r < O && samples.size() < 65536u; r += row_step) {
        uint32_t gr = row0 + r;
        float rsc = inv_row_scale ? inv_row_scale[gr] : 1.0f;
        float mn = 0.0f, mx = 0.0f, mean = 0.0f, rms = 0.0f;
        dequant_row_slice_scaled(wref, gr, col0, K, col_scale, rsc, wr, mn, mx, mean, rms);
        if (!std::isfinite(rms) || rms < 1e-7f) continue;
        const float inv_rms = 1.0f / rms;
        for (uint32_t k = 0; k < K; k += col_step) {
            float v = wr[k] * inv_rms;
            if (std::isfinite(v)) {
                samples.push_back(std::clamp(v, -16.0f, 16.0f));
            }
        }
    }

    const size_t N = samples.size();
    if (N < 256u) return;

    std::sort(samples.begin(), samples.end());
    auto& pref  = ws.lm_pref;
    auto& pref2 = ws.lm_pref2;
    pref.resize(N + 1u);
    pref2.resize(N + 1u);
    pref[0] = 0.0;
    pref2[0] = 0.0;
    for (size_t i = 0; i < N; ++i) {
        double v = static_cast<double>(samples[i]);
        pref[i + 1u]  = pref[i]  + v;
        pref2[i + 1u] = pref2[i] + v * v;
    }

    auto run_lloyd_max = [&](float c[16], int n_iters) {
        for (int it = 0; it < n_iters; ++it) {
            std::sort(c, c + 16);
            size_t b[17];
            b[0] = 0u;
            b[16] = N;
            for (int j = 0; j < 15; ++j) {
                float thr = 0.5f * (c[j] + c[j + 1]);
                b[j + 1] = static_cast<size_t>(
                    std::lower_bound(samples.begin() + static_cast<std::ptrdiff_t>(b[j]), samples.end(), thr)
                    - samples.begin());
            }
            bool changed = false;
            for (int j = 0; j < 16; ++j) {
                size_t cnt = b[j + 1] - b[j];
                if (cnt > 0u) {
                    float nc = static_cast<float>((pref[b[j + 1]] - pref[b[j]]) / static_cast<double>(cnt));
                    if (std::fabs(nc - c[j]) > 1e-5f) changed = true;
                    c[j] = nc;
                }
            }
            if (!changed) break;
        }
    };

    double best_sse = std::numeric_limits<double>::infinity();
    float  best_norm[16];
    float  best_cmax = 2.86f;
    std::memcpy(best_norm, kNf4Raw, sizeof(best_norm));

    auto eval_candidate = [&](const float c_in[16]) {
        float c[16];
        std::memcpy(c, c_in, sizeof(c));
        std::sort(c, c + 16);
        float cmax = std::max(std::fabs(c[0]), std::fabs(c[15]));
        if (!std::isfinite(cmax) || cmax < 1e-4f) return;

        float lut[16];
        for (int j = 0; j < 16; ++j) {
            float u = std::clamp(c[j] / cmax, -1.0f, 1.0f);
            if (std::fabs(u) < 1e-7f) u = 0.0f;
            uint16_t hb = f32_to_f16_bits(u);
            if (hb == 0x8000u) hb = 0x0000u;
            lut[j] = f16_bits_to_f32(hb);
        }
        // Reject the candidate unless adjacent FP16 LUT entries increase by more than 1e-3.
        for (int j = 0; j < 15; ++j) {
            if (!(lut[j + 1] > lut[j] + 1e-3f)) return;
        }
        float mids[15];
        for (int j = 0; j < 15; ++j) mids[j] = 0.5f * (lut[j] + lut[j + 1]);

        float sc = cmax;
        size_t b[17];
        b[0] = 0u;
        b[16] = N;
        for (int pass = 0; pass < 3; ++pass) {
            for (int j = 0; j < 15; ++j) {
                float thr = mids[j] * sc;
                b[j + 1] = static_cast<size_t>(
                    std::lower_bound(samples.begin() + static_cast<std::ptrdiff_t>(b[j]), samples.end(), thr)
                    - samples.begin());
            }
            if (pass < 2) {
                double num = 0.0, den = 0.0;
                for (int j = 0; j < 16; ++j) {
                    size_t cnt = b[j + 1] - b[j];
                    if (cnt == 0u) continue;
                    double lj = static_cast<double>(lut[j]);
                    num += lj * (pref[b[j + 1]] - pref[b[j]]);
                    den += lj * lj * static_cast<double>(cnt);
                }
                if (den > 1e-12 && num > 1e-12) {
                    sc = std::clamp(static_cast<float>(num / den), 0.5f, 16.0f);
                }
            }
        }
        double sse = 0.0;
        for (int j = 0; j < 16; ++j) {
            size_t cnt = b[j + 1] - b[j];
            if (cnt == 0u) continue;
            double sj  = pref[b[j + 1]]  - pref[b[j]];
            double s2j = pref2[b[j + 1]] - pref2[b[j]];
            double qv  = static_cast<double>(lut[j]) * static_cast<double>(sc);
            sse += s2j - 2.0 * qv * sj + qv * qv * static_cast<double>(cnt);
        }
        if (std::isfinite(sse) && sse < best_sse) {
            best_sse = sse;
            best_cmax = sc;
            std::memcpy(best_norm, lut, sizeof(best_norm));
        }
    };

    // Candidate 0: the NF4 table without iteration, so the result is never worse than NF4 on the samples.
    float c0[16];
    for (int j = 0; j < 16; ++j) c0[j] = kNf4Raw[j] * 2.86f;
    eval_candidate(c0);

    // Candidate 1: Lloyd-Max initialized from NF4.
    float c1[16];
    std::memcpy(c1, c0, sizeof(c1));
    run_lloyd_max(c1, 32);
    eval_candidate(c1);

    // Candidate 2: Lloyd-Max initialized from symmetrized empirical quantiles, with no zero entry.
    float c2[16];
    for (int j = 0; j < 8; ++j) {
        size_t i_hi = ((static_cast<size_t>(16 + 2 * j + 1) * N) / 32u);
        size_t i_lo = ((static_cast<size_t>(16 - 2 * j - 1) * N) / 32u);
        i_hi = std::min(i_hi, N - 1u);
        i_lo = std::min(i_lo, N - 1u);
        float mag = 0.5f * (std::fabs(samples[i_hi]) + std::fabs(samples[i_lo]));
        c2[8 + j] =  mag;
        c2[7 - j] = -mag;
    }
    run_lloyd_max(c2, 32);
    eval_candidate(c2);

    // Candidate 3: Lloyd-Max initialized from the 16 empirical quantiles, not symmetrized.
    float c3[16];
    for (int j = 0; j < 16; ++j) {
        size_t idx = std::min(((static_cast<size_t>(2 * j + 1) * N) / 32u), N - 1u);
        c3[j] = samples[idx];
    }
    run_lloyd_max(c3, 32);
    eval_candidate(c3);

    out_tbl.init_from_raw(best_norm, best_cmax);
}

inline uint32_t nf4_nearest_scalar(float wn, const float* m) {
    uint32_t lo = 0u, hi = 15u;
    while (lo < hi) {
        uint32_t md = (lo + hi) >> 1;
        if (wn >= m[md]) lo = md + 1u;
        else hi = md;
    }
    return lo;
}

inline float eval_nf4_err_scalar(const float* wr, uint32_t K, float sc, float inv_sc, const Lut16Tables& tbl) {
    float err = 0.0f;
    for (uint32_t k = 0; k < K; ++k) {
        uint32_t ix = nf4_nearest_scalar(wr[k] * inv_sc, tbl.mid_f32);
        float d = wr[k] - tbl.lut_f32[ix] * sc;
        err += d * d;
    }
    return err;
}

#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && defined(__ARM_FEATURE_FP16_FML)
// Branchless 4-level binary search over the 15 midpoints for 8 FP16 values at once.
// Returns uint16x8_t where each 16-bit lane holds (2*idx) | ((2*idx) << 8) for idx in [0..15].
inline uint16x8_t nf4_classify8_f16(float16x8_t wn,
                                    float16x8_t vm7, float16x8_t vm3, float16x8_t vm11,
                                    uint8x16_t lv2_tbl, uint8x16_t lv3_tbl,
                                    uint16x8_t v0100, uint16x8_t v0202, uint16x8_t v0404) {
    uint16x8_t c0 = vcgeq_f16(wn, vm7);
    float16x8_t m1 = vbslq_f16(c0, vm11, vm3);
    uint16x8_t c1 = vcgeq_f16(wn, m1);

    uint16x8_t idx = vorrq_u16(vandq_u16(c0, v0404), vandq_u16(c1, v0202));
    float16x8_t m2 = vreinterpretq_f16_u8(vqtbl1q_u8(lv2_tbl, vreinterpretq_u8_u16(vorrq_u16(idx, v0100))));
    uint16x8_t c2 = vcgeq_f16(wn, m2);

    idx = vorrq_u16(vshlq_n_u16(idx, 1), vandq_u16(c2, v0202));
    float16x8_t m3 = vreinterpretq_f16_u8(vqtbl1q_u8(lv3_tbl, vreinterpretq_u8_u16(vorrq_u16(idx, v0100))));
    uint16x8_t c3 = vcgeq_f16(wn, m3);

    return vorrq_u16(vshlq_n_u16(idx, 1), vandq_u16(c3, v0202));
}

// Squared error of a normalized FP16 row against the LUT at one scale, 16 weights per iteration.
inline float eval_nf4_err_f16(const __fp16* rn, uint32_t K, float sc, float ratio, const Lut16Tables& tbl) {
    float16x8_t vr = vdupq_n_f16(static_cast<float16_t>(ratio));
    float16x8_t vm7  = vdupq_n_f16(tbl.mid_h[7]);
    float16x8_t vm3  = vdupq_n_f16(tbl.mid_h[3]);
    float16x8_t vm11 = vdupq_n_f16(tbl.mid_h[11]);
    uint8x16_t lv2_tbl = vld1q_u8(reinterpret_cast<const uint8_t*>(tbl.lv2_f16));
    uint8x16_t lv3_tbl = vld1q_u8(reinterpret_cast<const uint8_t*>(tbl.lv3_f16));
    uint8x16x2_t lut_tbl2;
    lut_tbl2.val[0] = vld1q_u8(reinterpret_cast<const uint8_t*>(tbl.lut_f16));
    lut_tbl2.val[1] = vld1q_u8(reinterpret_cast<const uint8_t*>(tbl.lut_f16 + 8));
    uint16x8_t v0100 = vdupq_n_u16(0x0100u);
    uint16x8_t v0202 = vdupq_n_u16(0x0202u);
    uint16x8_t v0404 = vdupq_n_u16(0x0404u);

    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);

    uint32_t k = 0;
    for (; k + 16u <= K; k += 16u) {
        float16x8_t wn0 = vmulq_f16(vld1q_f16(rn + k), vr);
        float16x8_t wn1 = vmulq_f16(vld1q_f16(rn + k + 8u), vr);
        uint16x8_t idx0 = nf4_classify8_f16(wn0, vm7, vm3, vm11, lv2_tbl, lv3_tbl, v0100, v0202, v0404);
        uint16x8_t idx1 = nf4_classify8_f16(wn1, vm7, vm3, vm11, lv2_tbl, lv3_tbl, v0100, v0202, v0404);
        float16x8_t q0 = vreinterpretq_f16_u8(vqtbl2q_u8(lut_tbl2, vreinterpretq_u8_u16(vorrq_u16(idx0, v0100))));
        float16x8_t q1 = vreinterpretq_f16_u8(vqtbl2q_u8(lut_tbl2, vreinterpretq_u8_u16(vorrq_u16(idx1, v0100))));
        float16x8_t d0 = vsubq_f16(wn0, q0);
        float16x8_t d1 = vsubq_f16(wn1, q1);
        acc0 = vfmlalq_low_f16(acc0, d0, d0);
        acc1 = vfmlalq_high_f16(acc1, d0, d0);
        acc2 = vfmlalq_low_f16(acc2, d1, d1);
        acc3 = vfmlalq_high_f16(acc3, d1, d1);
    }
    for (; k + 8u <= K; k += 8u) {
        float16x8_t wn0 = vmulq_f16(vld1q_f16(rn + k), vr);
        uint16x8_t idx0 = nf4_classify8_f16(wn0, vm7, vm3, vm11, lv2_tbl, lv3_tbl, v0100, v0202, v0404);
        float16x8_t q0 = vreinterpretq_f16_u8(vqtbl2q_u8(lut_tbl2, vreinterpretq_u8_u16(vorrq_u16(idx0, v0100))));
        float16x8_t d0 = vsubq_f16(wn0, q0);
        acc0 = vfmlalq_low_f16(acc0, d0, d0);
        acc1 = vfmlalq_high_f16(acc1, d0, d0);
    }
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
    for (; k < K; ++k) {
        float wn = static_cast<float>(rn[k]) * ratio;
        uint32_t ix = nf4_nearest_scalar(wn, tbl.mid_f32);
        float d = wn - tbl.lut_f32[ix];
        s += d * d;
    }
    return s * (sc * sc);
}

// eval_nf4_err_f16 for two scales in one pass, so the row is loaded once for both.
inline void eval_nf4_err_2p_f16(const __fp16* rn, uint32_t K,
                                float sc0, float ratio0,
                                float sc1, float ratio1,
                                const Lut16Tables& tbl,
                                float& e0, float& e1) {
    float16x8_t vr0  = vdupq_n_f16(static_cast<float16_t>(ratio0));
    float16x8_t vr1  = vdupq_n_f16(static_cast<float16_t>(ratio1));
    float16x8_t vm7  = vdupq_n_f16(tbl.mid_h[7]);
    float16x8_t vm3  = vdupq_n_f16(tbl.mid_h[3]);
    float16x8_t vm11 = vdupq_n_f16(tbl.mid_h[11]);
    uint8x16_t lv2_tbl = vld1q_u8(reinterpret_cast<const uint8_t*>(tbl.lv2_f16));
    uint8x16_t lv3_tbl = vld1q_u8(reinterpret_cast<const uint8_t*>(tbl.lv3_f16));
    uint8x16x2_t lut_tbl2;
    lut_tbl2.val[0] = vld1q_u8(reinterpret_cast<const uint8_t*>(tbl.lut_f16));
    lut_tbl2.val[1] = vld1q_u8(reinterpret_cast<const uint8_t*>(tbl.lut_f16 + 8));
    uint16x8_t v0100 = vdupq_n_u16(0x0100u);
    uint16x8_t v0202 = vdupq_n_u16(0x0202u);
    uint16x8_t v0404 = vdupq_n_u16(0x0404u);

    float32x4_t a0l = vdupq_n_f32(0.0f), a0h = vdupq_n_f32(0.0f);
    float32x4_t a1l = vdupq_n_f32(0.0f), a1h = vdupq_n_f32(0.0f);

    uint32_t k = 0;
    for (; k + 8u <= K; k += 8u) {
        float16x8_t x = vld1q_f16(rn + k);
        float16x8_t wn0 = vmulq_f16(x, vr0);
        float16x8_t wn1 = vmulq_f16(x, vr1);
        uint16x8_t idx0 = nf4_classify8_f16(wn0, vm7, vm3, vm11, lv2_tbl, lv3_tbl, v0100, v0202, v0404);
        uint16x8_t idx1 = nf4_classify8_f16(wn1, vm7, vm3, vm11, lv2_tbl, lv3_tbl, v0100, v0202, v0404);
        float16x8_t q0 = vreinterpretq_f16_u8(vqtbl2q_u8(lut_tbl2, vreinterpretq_u8_u16(vorrq_u16(idx0, v0100))));
        float16x8_t q1 = vreinterpretq_f16_u8(vqtbl2q_u8(lut_tbl2, vreinterpretq_u8_u16(vorrq_u16(idx1, v0100))));
        float16x8_t d0 = vsubq_f16(wn0, q0);
        float16x8_t d1 = vsubq_f16(wn1, q1);
        a0l = vfmlalq_low_f16(a0l, d0, d0);
        a0h = vfmlalq_high_f16(a0h, d0, d0);
        a1l = vfmlalq_low_f16(a1l, d1, d1);
        a1h = vfmlalq_high_f16(a1h, d1, d1);
    }
    float s0 = vaddvq_f32(vaddq_f32(a0l, a0h));
    float s1 = vaddvq_f32(vaddq_f32(a1l, a1h));
    for (; k < K; ++k) {
        float xv = static_cast<float>(rn[k]);
        float wn0 = xv * ratio0;
        float wn1 = xv * ratio1;
        float d0 = wn0 - tbl.lut_f32[nf4_nearest_scalar(wn0, tbl.mid_f32)];
        float d1 = wn1 - tbl.lut_f32[nf4_nearest_scalar(wn1, tbl.mid_f32)];
        s0 += d0 * d0;
        s1 += d1 * d1;
    }
    e0 = s0 * (sc0 * sc0);
    e1 = s1 * (sc1 * sc1);
}

// Packs 16 weights into 8 bytes of LUT indices per iteration, low nibble first.
inline void pack_nf4_row_neon(const float* wr, uint32_t K, float inv_sc, const Lut16Tables& tbl, uint8_t* dst) {
    float32x4_t vinv = vdupq_n_f32(inv_sc);
    float16x8_t vm7  = vdupq_n_f16(tbl.mid_h[7]);
    float16x8_t vm3  = vdupq_n_f16(tbl.mid_h[3]);
    float16x8_t vm11 = vdupq_n_f16(tbl.mid_h[11]);
    uint8x16_t lv2_tbl = vld1q_u8(reinterpret_cast<const uint8_t*>(tbl.lv2_f16));
    uint8x16_t lv3_tbl = vld1q_u8(reinterpret_cast<const uint8_t*>(tbl.lv3_f16));
    uint16x8_t v0100 = vdupq_n_u16(0x0100u);
    uint16x8_t v0202 = vdupq_n_u16(0x0202u);
    uint16x8_t v0404 = vdupq_n_u16(0x0404u);

    uint32_t k = 0;
    for (; k + 16u <= K; k += 16u) {
        float16x8_t wn0 = vcvt_high_f16_f32(
            vcvt_f16_f32(vmulq_f32(vld1q_f32(wr + k +  0u), vinv)),
            vmulq_f32(vld1q_f32(wr + k +  4u), vinv));
        float16x8_t wn1 = vcvt_high_f16_f32(
            vcvt_f16_f32(vmulq_f32(vld1q_f32(wr + k +  8u), vinv)),
            vmulq_f32(vld1q_f32(wr + k + 12u), vinv));
        uint16x8_t idx0 = nf4_classify8_f16(wn0, vm7, vm3, vm11, lv2_tbl, lv3_tbl, v0100, v0202, v0404);
        uint16x8_t idx1 = nf4_classify8_f16(wn1, vm7, vm3, vm11, lv2_tbl, lv3_tbl, v0100, v0202, v0404);
        // Each lane's low byte is 2*idx and bit 8 is 0, so a narrowing shift right by 1 gives idx in [0..15].
        uint8x8_t b0 = vshrn_n_u16(idx0, 1);
        uint8x8_t b1 = vshrn_n_u16(idx1, 1);
        uint8x8_t even = vuzp1_u8(b0, b1);
        uint8x8_t odd  = vuzp2_u8(b0, b1);
        vst1_u8(dst + (k >> 1), vorr_u8(even, vshl_n_u8(odd, 4)));
    }
    for (; k < K; k += 2u) {
        uint32_t q0 = nf4_nearest_scalar(wr[k] * inv_sc, tbl.mid_f32);
        uint32_t q1 = (k + 1u < K) ? nf4_nearest_scalar(wr[k + 1u] * inv_sc, tbl.mid_f32) : 0u;
        dst[k >> 1] = static_cast<uint8_t>((q0 & 0xFu) | ((q1 & 0xFu) << 4));
    }
}
#endif

// Quantizes an [O, K] slice row by row to nf4: 4-bit indices into the fitted LUT (the NF4 table without mse_clip).
void quantize_slice_nf4(const RawWeightRef& wref, uint32_t row0, uint32_t O,
                        uint32_t col0, uint32_t K,
                        const float* col_scale, const float* inv_row_scale,
                        bool mse_clip, WorkerScratch& ws,
                        uint16_t out_lut_f16[16]) {
    Lut16Tables tbl;
    if (mse_clip) {
        fit_lloyd_max_lut16(wref, row0, O, col0, K, col_scale, inv_row_scale, ws, tbl);
    } else {
        tbl = nf4_tables();
    }
    std::memcpy(out_lut_f16, tbl.lut_f16, 16u * sizeof(uint16_t));

    ws.d_i4.resize(static_cast<size_t>(O) * (K / 2u));
    ws.s_f16.resize(O);
    ws.row_f32.resize(K);
    ws.row_f16.resize(K);

    float* wr = ws.row_f32.data();
    __fp16* rn = ws.row_f16.data();
    (void)rn;

    for (uint32_t r = 0; r < O; ++r) {
        uint32_t gr = row0 + r;
        float rsc = inv_row_scale ? inv_row_scale[gr] : 1.0f;
        float wmin0 = 0.0f, wmax0 = 0.0f, wmean0 = 0.0f, wrms0 = 0.0f;
        dequant_row_slice_scaled(wref, gr, col0, K, col_scale, rsc, wr, wmin0, wmax0, wmean0, wrms0);
        const float amax0 = std::max(std::fabs(wmin0), std::fabs(wmax0));

        uint16_t best_sc_h = scale_to_f16_bits(amax0);
        float best_sc = f16_bits_to_scale(best_sc_h);

        if (mse_clip && amax0 > 1e-6f && wrms0 > 1e-7f) {
            float best_err = 1e38f;
            bool built_rn = false;
            auto ensure_rn = [&]() {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && defined(__ARM_FEATURE_FP16_FML)
                if (!built_rn) {
                    build_norm_f16(wr, K, 1.0f / amax0, rn);
                    built_rn = true;
                }
#else
                (void)built_rn;
#endif
            };

            const float sc_nom = wrms0 * tbl.cmax;
            const float coarse_scales[8] = {
                sc_nom * 0.65f, sc_nom * 0.78f, sc_nom * 0.90f,
                sc_nom * 1.00f, sc_nom * 1.12f, sc_nom * 1.28f,
                amax0 * 0.85f,  amax0
            };

            uint16_t seen_sch[12] = {};
            int n_seen = 0;
            auto is_new_sch = [&](uint16_t h) -> bool {
                for (int s = 0; s < n_seen; ++s) if (seen_sch[s] == h) return false;
                if (n_seen < 12) seen_sch[n_seen++] = h;
                return true;
            };

            auto eval_batch = [&](const float* cands, int n_cands) {
                uint16_t f16_h[8];
                float    f16_s[8];
                int n_f16 = 0;
                for (int i = 0; i < n_cands; ++i) {
                    uint16_t h = scale_to_f16_bits(cands[i]);
                    if (!is_new_sch(h)) continue;
                    float sc = f16_bits_to_scale(h);
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && defined(__ARM_FEATURE_FP16_FML)
                    if ((amax0 / sc) < 128.0f) {
                        f16_h[n_f16] = h;
                        f16_s[n_f16] = sc;
                        ++n_f16;
                        continue;
                    }
#endif
                    float err = eval_nf4_err_scalar(wr, K, sc, 1.0f / sc, tbl);
                    if (err < best_err) { best_err = err; best_sc_h = h; best_sc = sc; }
                }
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && defined(__ARM_FEATURE_FP16_FML)
                if (n_f16 > 0) {
                    ensure_rn();
                    int i = 0;
                    for (; i + 1 < n_f16; i += 2) {
                        float e0 = 0.0f, e1 = 0.0f;
                        eval_nf4_err_2p_f16(rn, K, f16_s[i], amax0 / f16_s[i],
                                            f16_s[i + 1], amax0 / f16_s[i + 1], tbl, e0, e1);
                        if (e0 < best_err) { best_err = e0; best_sc_h = f16_h[i];     best_sc = f16_s[i]; }
                        if (e1 < best_err) { best_err = e1; best_sc_h = f16_h[i + 1]; best_sc = f16_s[i + 1]; }
                    }
                    if (i < n_f16) {
                        float e0 = eval_nf4_err_f16(rn, K, f16_s[i], amax0 / f16_s[i], tbl);
                        if (e0 < best_err) { best_err = e0; best_sc_h = f16_h[i]; best_sc = f16_s[i]; }
                    }
                }
#else
                (void)f16_h; (void)f16_s; (void)n_f16;
#endif
            };

            eval_batch(coarse_scales, 8);
            const float fine_scales[2] = { best_sc * 0.94f, best_sc * 1.06f };
            eval_batch(fine_scales, 2);
        }

        ws.s_f16[r] = best_sc_h;
        uint8_t* dst = ws.d_i4.data() + static_cast<size_t>(r) * (K / 2u);
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && defined(__ARM_FEATURE_FP16_FML)
        pack_nf4_row_neon(wr, K, 1.0f / best_sc, tbl, dst);
#else
        float inv_sc = 1.0f / best_sc;
        for (uint32_t k = 0; k < K; k += 2u) {
            uint32_t q0 = nf4_nearest_scalar(wr[k] * inv_sc, tbl.mid_f32);
            uint32_t q1 = (k + 1u < K) ? nf4_nearest_scalar(wr[k + 1u] * inv_sc, tbl.mid_f32) : 0u;
            dst[k >> 1] = static_cast<uint8_t>((q0 & 0xFu) | ((q1 & 0xFu) << 4));
        }
#endif
    }
}

uint32_t choose_subblocks(uint32_t inter) {
    if (inter == 0u) return 0u;
    const uint32_t min_sub = 256u;
    for (uint32_t n : {4u, 3u, 2u, 1u}) {
        if ((inter % n) == 0u) {
            uint32_t sub = inter / n;
            if (sub >= min_sub && (sub % 256u) == 0u) return n;
        }
    }
    return 0u;
}

std::vector<int> parse_layers_spec(const std::string& spec, int n_layers) {
    std::vector<int> out;
    if (n_layers <= 0) {
        throw std::runtime_error("Invalid num_hidden_layers=" + std::to_string(n_layers));
    }
    if (spec.empty() || spec == "all") {
        out.reserve(static_cast<size_t>(n_layers));
        for (int i = 0; i < n_layers; ++i) out.push_back(i);
        return out;
    }
    auto parse_nonneg = [&](const std::string& tok) -> int {
        if (tok.empty()) throw std::runtime_error("Invalid --layers spec: \"" + spec + "\"");
        int64_t val = 0;
        for (char c : tok) {
            if (c < '0' || c > '9') {
                throw std::runtime_error("Invalid --layers spec: \"" + spec + "\"");
            }
            val = val * 10 + (c - '0');
            if (val > 1000000) {
                throw std::runtime_error("Invalid --layers spec (out of range): \"" + spec + "\"");
            }
        }
        return static_cast<int>(val);
    };
    std::stringstream ss(spec);
    std::string part;
    while (std::getline(ss, part, ',')) {
        if (part.empty()) continue;
        size_t dash = part.find('-');
        if (dash != std::string::npos) {
            if (part.find('-', dash + 1) != std::string::npos) {
                throw std::runtime_error("Invalid --layers range: \"" + part + "\"");
            }
            int a = parse_nonneg(part.substr(0, dash));
            int b = parse_nonneg(part.substr(dash + 1));
            if (a > b) {
                throw std::runtime_error("Invalid --layers range (start > end): \"" + part + "\"");
            }
            if (a >= n_layers || b >= n_layers) {
                throw std::runtime_error("Out-of-range --layers range \"" + part +
                                         "\" (model has " + std::to_string(n_layers) + " layers: 0.." +
                                         std::to_string(n_layers - 1) + ")");
            }
            for (int i = a; i <= b; ++i) out.push_back(i);
        } else {
            int v = parse_nonneg(part);
            if (v >= n_layers) {
                throw std::runtime_error("Out-of-range --layers index " + std::to_string(v) +
                                         " (model has " + std::to_string(n_layers) + " layers: 0.." +
                                         std::to_string(n_layers - 1) + ")");
            }
            out.push_back(v);
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    if (out.empty()) {
        throw std::runtime_error("Empty --layers spec: \"" + spec + "\"");
    }
    return out;
}

float vec_median(const std::vector<float>& v, std::vector<float>& tmp) {
    if (v.empty()) return 1e-5f;
    tmp = v;
    size_t mid = tmp.size() / 2u;
    std::nth_element(tmp.begin(), tmp.begin() + static_cast<std::ptrdiff_t>(mid), tmp.end());
    return std::max(tmp[mid], 1e-5f);
}

// Writes the iOS18 MIL program, weight.bin, coremldata.bin and inv1 .npy for one MLP layer.
// Makes two passes over the source weights and holds one dequantized row at a time.
bool build_one_layer(const ShardPool& pool,
                     const std::unordered_map<std::string, std::string>& wmap,
                     const std::string& pfx,
                     const std::vector<uint8_t>& coremldata_bytes,
                     WorkerScratch& ws,
                     const std::string& out_dir,
                     const std::string& fmt,
                     const std::string& tag,
                     int L,
                     uint32_t HID, uint32_t INTER, uint32_t n_sb,
                     int rows, bool conv4d, float alpha, float max_sq_scale, bool mse_clip) {
    const uint32_t PW  = ((HID + 64u) / 64u) * 64u;
    const uint32_t SUB = INTER / n_sb;
    const uint32_t DK  = SUB / 2u;

    std::string name = "L" + std::to_string(L) + "_mlp_p0_" + tag;
    std::string mlc_path = out_dir + "/" + name + ".mlmodelc";
    std::string inv1_path = out_dir + "/pieces_inv1_" + tag + "_L" + std::to_string(L) + ".npy";

    std::string pre = pfx + "layers." + std::to_string(L) + ".mlp.";
    RawWeightRef ref_g, ref_u, ref_d;
    if (!resolve_weight_ref(pool, wmap, pre + "gate_proj", INTER, HID, ref_g)) return false;
    if (!resolve_weight_ref(pool, wmap, pre + "up_proj",   INTER, HID, ref_u)) return false;
    if (!resolve_weight_ref(pool, wmap, pre + "down_proj", HID, INTER, ref_d)) return false;

    // Pass 1: weight-only SmoothQuant scales from column maxima, normalized by their median and clamped.
    const float exp_w = -(1.0f - alpha);
    const float s_hi = std::max(1.0f, max_sq_scale);
    const float s_lo = 1.0f / s_hi;
    const bool do_sq = (std::fabs(exp_w) > 1e-4f && s_hi > 1.001f);

    ws.inv1_f16.resize(HID);
    const float* s1_ptr = nullptr;
    const float* s2_ptr = nullptr;
    const float* inv_s2_ptr = nullptr;

    if (do_sq) {
        ws.aw1.assign(HID, 1e-5f);
        accumulate_col_amax(ref_g, ws.aw1.data());
        accumulate_col_amax(ref_u, ws.aw1.data());
        float med1 = vec_median(ws.aw1, ws.tmp_med);
        float inv_med1 = 1.0f / med1;
        ws.s1.resize(HID);
        for (uint32_t k = 0; k < HID; ++k) {
            float s1_raw = std::clamp(std::pow(ws.aw1[k] * inv_med1, exp_w), s_lo, s_hi);
            ws.inv1_f16[k] = f32_to_f16_bits(1.0f / s1_raw);
            // s1[k] is the reciprocal of the stored FP16 inv1[k], so the two cancel after rounding.
            float inv1_q = f16_bits_to_f32(ws.inv1_f16[k]);
            ws.s1[k] = (inv1_q > 1e-6f) ? (1.0f / inv1_q) : s1_raw;
        }

        ws.aw2.assign(INTER, 1e-5f);
        accumulate_col_amax(ref_d, ws.aw2.data());
        float med2 = vec_median(ws.aw2, ws.tmp_med);
        float inv_med2 = 1.0f / med2;
        ws.s2.resize(INTER);
        // ws.aw2 is reused to hold 1.0f / s2[r], the row scale of up_proj.
        for (uint32_t k = 0; k < INTER; ++k) {
            float s2k = std::clamp(std::pow(ws.aw2[k] * inv_med2, exp_w), s_lo, s_hi);
            ws.s2[k] = s2k;
            ws.aw2[k] = 1.0f / s2k;
        }
        s1_ptr = ws.s1.data();
        s2_ptr = ws.s2.data();
        inv_s2_ptr = ws.aw2.data();
    } else {
        uint16_t one_h = f32_to_f16_bits(1.0f);
        std::fill(ws.inv1_f16.begin(), ws.inv1_f16.end(), one_h);
    }

    // Pass 2: quantize each linear row by row and append it to the BlobWriter.
    ws.bw.reset();
    std::ostringstream mil;
    const bool is_nf4  = (fmt == "nf4");
    const bool is_lut4 = (fmt == "lut4" || is_nf4);

    ws.z_sub.assign(SUB, 0u);
    ws.z_hid.assign(HID, 0u);
    uint64_t bias_sub_off = ws.bw.add_blob(BlobWriter::kDTypeFP16, ws.z_sub.data(), ws.z_sub.size() * 2u);
    uint64_t bias_hid_off = ws.bw.add_blob(BlobWriter::kDTypeFP16, ws.z_hid.data(), ws.z_hid.size() * 2u);

    uint16_t lut_i4[16];
    for (int i = 0; i < 16; ++i) lut_i4[i] = f32_to_f16_bits(static_cast<float>(i < 8 ? i : i - 16));

    auto act_shape = [&](uint32_t C) -> std::string {
        if (conv4d) return "[1, " + std::to_string(C) + ", 1, " + std::to_string(rows) + "]";
        return "[" + std::to_string(rows) + ", " + std::to_string(C) + "]";
    };

    mil << "program(1.3)\n"
        << "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3600.16.1\"}, {\"coremlc-version\", \"3600.25.2\"}})]\n"
        << "{\n"
        << "    func main<ios18>(tensor<fp16, " << act_shape(PW) << "> x) {\n";
    if (conv4d) {
        mil << "            tensor<int32, [4]> slice_by_size_0_begin_0 = const()[name = string(\"slice_by_size_0_begin_0\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
            << "            tensor<int32, [4]> slice_by_size_0_size_0 = const()[name = string(\"slice_by_size_0_size_0\"), val = tensor<int32, [4]>([1, " << HID << ", 1, " << rows << "])];\n"
            << "            tensor<fp16, " << act_shape(HID) << "> slice_by_size_0 = slice_by_size(begin = slice_by_size_0_begin_0, size = slice_by_size_0_size_0, x = x)[name = string(\"slice_by_size_0\")];\n"
            << "            tensor<int32, [4]> slice_by_size_1_begin_0 = const()[name = string(\"slice_by_size_1_begin_0\"), val = tensor<int32, [4]>([0, " << HID << ", 0, 0])];\n"
            << "            tensor<int32, [4]> slice_by_size_1_size_0 = const()[name = string(\"slice_by_size_1_size_0\"), val = tensor<int32, [4]>([1, 1, 1, " << rows << "])];\n"
            << "            tensor<fp16, " << act_shape(1u) << "> slice_by_size_1 = slice_by_size(begin = slice_by_size_1_begin_0, size = slice_by_size_1_size_0, x = x)[name = string(\"slice_by_size_1\")];\n"
            << "            tensor<int32, [2]> conv_strides = const()[name = string(\"conv_strides\"), val = tensor<int32, [2]>([1, 1])];\n"
            << "            tensor<int32, [2]> conv_dilations = const()[name = string(\"conv_dilations\"), val = tensor<int32, [2]>([1, 1])];\n"
            << "            tensor<int32, [4]> conv_pad = const()[name = string(\"conv_pad\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
            << "            string conv_pad_type = const()[name = string(\"conv_pad_type\"), val = string(\"valid\")];\n"
            << "            int32 conv_groups = const()[name = string(\"conv_groups\"), val = int32(1)];\n"
            << "            tensor<int32, [1]> rmax_axes = const()[name = string(\"rmax_axes\"), val = tensor<int32, [1]>([1])];\n"
            << "            int32 split_axis = const()[name = string(\"split_axis\"), val = int32(1)];\n";
    } else {
        mil << "            tensor<int32, [2]> slice_by_size_0_begin_0 = const()[name = string(\"slice_by_size_0_begin_0\"), val = tensor<int32, [2]>([0, 0])];\n"
            << "            tensor<int32, [2]> slice_by_size_0_size_0 = const()[name = string(\"slice_by_size_0_size_0\"), val = tensor<int32, [2]>([" << rows << ", " << HID << "])];\n"
            << "            tensor<fp16, " << act_shape(HID) << "> slice_by_size_0 = slice_by_size(begin = slice_by_size_0_begin_0, size = slice_by_size_0_size_0, x = x)[name = string(\"slice_by_size_0\")];\n"
            << "            tensor<int32, [2]> slice_by_size_1_begin_0 = const()[name = string(\"slice_by_size_1_begin_0\"), val = tensor<int32, [2]>([0, " << HID << "])];\n"
            << "            tensor<int32, [2]> slice_by_size_1_size_0 = const()[name = string(\"slice_by_size_1_size_0\"), val = tensor<int32, [2]>([" << rows << ", 1])];\n"
            << "            tensor<fp16, " << act_shape(1u) << "> slice_by_size_1 = slice_by_size(begin = slice_by_size_1_begin_0, size = slice_by_size_1_size_0, x = x)[name = string(\"slice_by_size_1\")];\n"
            << "            tensor<int32, [1]> rmax_axes = const()[name = string(\"rmax_axes\"), val = tensor<int32, [1]>([-1])];\n"
            << "            int32 split_axis = const()[name = string(\"split_axis\"), val = int32(-1)];\n";
    }
    mil << "            fp16 q8_scale = const()[name = string(\"q8_scale\"), val = fp16(0x1.02p-7)];\n"
        << "            string q8_dtype = const()[name = string(\"q8_dtype\"), val = string(\"int8\")];\n"
        << "            fp16 eps_c = const()[name = string(\"eps_c\"), val = fp16(0x1.a38p-14)];\n"
        << "            bool rmax_kd = const()[name = string(\"rmax_kd\"), val = bool(true)];\n"
        << "            tensor<int32, [2]> split_sizes = const()[name = string(\"split_sizes\"), val = tensor<int32, [2]>([" << DK << ", " << DK << "])];\n"
        << "            tensor<fp16, [" << SUB << "]> bias_sub = const()[name = string(\"bias_sub\"), val = tensor<fp16, [" << SUB << "]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" << bias_sub_off << ")))];\n"
        << "            tensor<fp16, [" << HID << "]> bias_hid = const()[name = string(\"bias_hid\"), val = tensor<fp16, [" << HID << "]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" << bias_hid_off << ")))];\n"
        << "            tensor<int8, " << act_shape(HID) << "> x_q8 = quantize(input = slice_by_size_0, output_dtype = q8_dtype, scale = q8_scale)[name = string(\"x_q8\")];\n"
        << "            tensor<fp16, " << act_shape(HID) << "> x_dq = dequantize(input = x_q8, scale = q8_scale)[name = string(\"x_dq\")];\n";

    auto emit_linear = [&](uint32_t li, const RawWeightRef& wref, uint32_t r0, uint32_t O,
                           uint32_t c0, uint32_t K, const float* col_sc, const float* inv_row_sc,
                           const std::string& x_var, const std::string& r_var,
                           const std::string& bias_var, const std::string& out_var) {
        const std::string w_sh  = conv4d ? ("[" + std::to_string(O) + ", " + std::to_string(K) + ", 1, 1]")
                                         : ("[" + std::to_string(O) + ", " + std::to_string(K) + "]");
        const std::string p_sh  = conv4d ? ("[" + std::to_string(O) + ", 1, 1, 1]")
                                         : ("[" + std::to_string(O) + ", 1]");
        const std::string sc_sh = conv4d ? ("[1, " + std::to_string(O) + ", 1, 1]")
                                         : ("[1, " + std::to_string(O) + "]");
        const std::string y_sh  = act_shape(O);
        if (is_lut4) {
            uint16_t lin_lut_f16[16];
            if (is_nf4) {
                quantize_slice_nf4(wref, r0, O, c0, K, col_sc, inv_row_sc, mse_clip, ws, lin_lut_f16);
            } else {
                quantize_slice_lut4_sym(wref, r0, O, c0, K, col_sc, inv_row_sc, mse_clip, ws);
                std::memcpy(lin_lut_f16, lut_i4, sizeof(lin_lut_f16));
            }
            uint64_t ioff = ws.bw.add_blob(BlobWriter::kDTypeUInt4, ws.d_i4.data(), ws.d_i4.size());
            uint64_t loff = ws.bw.add_blob(BlobWriter::kDTypeFP16, lin_lut_f16, 32u);
            uint64_t soff = ws.bw.add_blob(BlobWriter::kDTypeFP16, ws.s_f16.data(), ws.s_f16.size() * 2u);
            const std::string lut_sh = conv4d ? "[1, 1, 1, 1, 16, 1]" : "[1, 1, 16, 1]";
            mil << "            tensor<fp16, " << w_sh << "> linear_" << li << "_weight_lut4 = constexpr_lut_to_dense("
                << "indices = tensor<uint4, " << w_sh << ">(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" << ioff << "))), "
                << "lut = tensor<fp16, " << lut_sh << ">(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" << loff << "))))"
                << "[name = string(\"linear_" << li << "_weight_lut4\")];\n";
            mil << "            tensor<fp16, " << sc_sh << "> linear_" << li << "_scale = const()"
                << "[name = string(\"linear_" << li << "_scale\"), val = tensor<fp16, " << sc_sh << ">(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" << soff << ")))];\n";
            if (conv4d) {
                mil << "            tensor<fp16, " << y_sh << "> linear_" << li
                    << " = conv(bias = " << bias_var << ", dilations = conv_dilations, groups = conv_groups, pad = conv_pad, pad_type = conv_pad_type, strides = conv_strides, weight = linear_" << li << "_weight_lut4, x = " << x_var << ")[name = string(\"linear_" << li << "\")];\n";
            } else {
                mil << "            tensor<fp16, " << y_sh << "> linear_" << li
                    << " = linear(bias = " << bias_var << ", weight = linear_" << li << "_weight_lut4, x = " << x_var << ")[name = string(\"linear_" << li << "\")];\n";
            }
            // Multiply scale by r_var first, so a small dot product does not underflow into FP16 subnormals.
            mil << "            tensor<fp16, " << y_sh << "> linear_" << li << "_sr = mul(x = linear_" << li << "_scale, y = " << r_var << ")[name = string(\"linear_" << li << "_sr\")];\n";
            mil << "            tensor<fp16, " << y_sh << "> " << out_var << " = mul(x = linear_" << li << ", y = linear_" << li << "_sr)[name = string(\"" << out_var << "\")];\n";
        } else {
            quantize_slice_hf4_asym(wref, r0, O, c0, K, col_sc, inv_row_sc, mse_clip, ws);
            uint64_t doff = ws.bw.add_blob(BlobWriter::kDTypeInt4, ws.d_i4.data(), ws.d_i4.size());
            uint64_t soff = ws.bw.add_blob(BlobWriter::kDTypeFP16, ws.s_f16.data(), ws.s_f16.size() * 2u);
            uint64_t ooff = ws.bw.add_blob(BlobWriter::kDTypeInt4, ws.o_i4.data(), ws.o_i4.size());
            mil << "            tensor<fp16, " << w_sh << "> linear_" << li << "_weight_0_quantized = constexpr_blockwise_shift_scale("
                << "data = tensor<int4, " << w_sh << ">(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" << doff << "))), "
                << "offset = tensor<int4, " << p_sh << ">(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" << ooff << "))), "
                << "scale = tensor<fp16, " << p_sh << ">(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" << soff << "))))"
                << "[name = string(\"linear_" << li << "_weight_0_quantized\")];\n";
            if (conv4d) {
                mil << "            tensor<fp16, " << y_sh << "> linear_" << li
                    << " = conv(bias = " << bias_var << ", dilations = conv_dilations, groups = conv_groups, pad = conv_pad, pad_type = conv_pad_type, strides = conv_strides, weight = linear_" << li << "_weight_0_quantized, x = " << x_var << ")[name = string(\"linear_" << li << "\")];\n";
            } else {
                mil << "            tensor<fp16, " << y_sh << "> linear_" << li
                    << " = linear(bias = " << bias_var << ", weight = linear_" << li << "_weight_0_quantized, x = " << x_var << ")[name = string(\"linear_" << li << "\")];\n";
            }
            mil << "            tensor<fp16, " << y_sh << "> " << out_var << " = mul(x = linear_" << li << ", y = " << r_var << ")[name = string(\"" << out_var << "\")];\n";
        }
    };

    std::string acc_var;
    for (uint32_t sb = 0; sb < n_sb; ++sb) {
        uint32_t o = sb * SUB;
        std::string sbs = std::to_string(sb);
        std::string g_var = "g_" + sbs;
        std::string u_var = "u_" + sbs;
        emit_linear(sb * 4u + 0u, ref_g, o, SUB, 0u, HID, s1_ptr, nullptr,    "x_dq", "slice_by_size_1", "bias_sub", g_var);
        emit_linear(sb * 4u + 1u, ref_u, o, SUB, 0u, HID, s1_ptr, inv_s2_ptr, "x_dq", "slice_by_size_1", "bias_sub", u_var);

        mil << "            tensor<fp16, " << act_shape(SUB) << "> silu_" << sbs << " = silu(x = " << g_var << ")[name = string(\"silu_" << sbs << "\")];\n"
            << "            tensor<fp16, " << act_shape(SUB) << "> act_" << sbs << " = mul(x = silu_" << sbs << ", y = " << u_var << ")[name = string(\"act_" << sbs << "\")];\n"
            << "            tensor<fp16, " << act_shape(DK) << "> sp_" << sbs << "_0, tensor<fp16, " << act_shape(DK) << "> sp_" << sbs << "_1 = split(axis = split_axis, split_sizes = split_sizes, x = act_" << sbs << ")[name = string(\"split_" << sbs << "\")];\n";

        std::string y_part[2];
        for (uint32_t k = 0; k < 2u; ++k) {
            std::string sk = sbs + "_" + std::to_string(k);
            std::string sp = "sp_" + sk;
            mil << "            tensor<fp16, " << act_shape(DK) << "> abs_" << sk << " = abs(x = " << sp << ")[name = string(\"abs_" << sk << "\")];\n"
                << "            tensor<fp16, " << act_shape(1u) << "> rmax_" << sk << " = reduce_max(axes = rmax_axes, keep_dims = rmax_kd, x = abs_" << sk << ")[name = string(\"rmax_" << sk << "\")];\n"
                << "            tensor<fp16, " << act_shape(1u) << "> r_" << sk << " = add(x = rmax_" << sk << ", y = eps_c)[name = string(\"r_" << sk << "\")];\n"
                << "            tensor<fp16, " << act_shape(DK) << "> n_" << sk << " = real_div(x = " << sp << ", y = r_" << sk << ")[name = string(\"n_" << sk << "\")];\n"
                << "            tensor<int8, " << act_shape(DK) << "> pq_" << sk << " = quantize(input = n_" << sk << ", output_dtype = q8_dtype, scale = q8_scale)[name = string(\"pq_" << sk << "\")];\n"
                << "            tensor<fp16, " << act_shape(DK) << "> pdq_" << sk << " = dequantize(input = pq_" << sk << ", scale = q8_scale)[name = string(\"pdq_" << sk << "\")];\n";
            y_part[k] = "yk_" + sk;
            emit_linear(sb * 4u + 2u + k, ref_d, 0u, HID, o + k * DK, DK, s2_ptr, nullptr, "pdq_" + sk, "r_" + sk, "bias_hid", y_part[k]);
        }
        std::string sb_sum = "sbsum_" + sbs;
        mil << "            tensor<fp16, " << act_shape(HID) << "> " << sb_sum << " = add(x = " << y_part[0] << ", y = " << y_part[1] << ")[name = string(\"" << sb_sum << "\")];\n";
        if (acc_var.empty()) {
            acc_var = sb_sum;
        } else {
            std::string next_acc = "acc_" + sbs;
            mil << "            tensor<fp16, " << act_shape(HID) << "> " << next_acc << " = add(x = " << acc_var << ", y = " << sb_sum << ")[name = string(\"" << next_acc << "\")];\n";
            acc_var = next_acc;
        }
    }

    mil << "            tensor<fp16, " << act_shape(HID) << "> down_proj = identity(x = " << acc_var << ")[name = string(\"down_proj\")];\n"
        << "        } -> (down_proj);\n"
        << "}\n";

    // The bundle and its inv1 file are published as a pair: both are written under a unique temporary suffix
    // and fsynced, then installed in the four steps below. mlc_path never exists without its matching inv1.
    const uint64_t seq = g_tmp_seq.fetch_add(1, std::memory_order_relaxed);
    const std::string uniq = std::to_string(static_cast<long long>(::getpid())) + "." + std::to_string(seq);
    std::string tmp_mlc  = mlc_path  + ".tmp." + uniq;
    std::string bak_mlc  = mlc_path  + ".bak." + uniq;
    std::string tmp_inv1 = inv1_path + ".tmp." + uniq;

    struct TmpDirGuard {
        std::string tmp_mlc, tmp_inv1;
        bool armed = true;
        ~TmpDirGuard() {
            if (!armed) return;
            std::error_code ec_g;
            if (!tmp_mlc.empty()) fs::remove_all(tmp_mlc, ec_g);
            if (!tmp_inv1.empty()) fs::remove(tmp_inv1, ec_g);
        }
    } tmp_guard{tmp_mlc, tmp_inv1, true};

    std::error_code ec;
    fs::remove_all(tmp_mlc, ec);
    fs::remove_all(bak_mlc, ec);
    fs::remove(tmp_inv1, ec);
    fs::create_directories(tmp_mlc + "/weights", ec);
    if (ec) return false;

    std::string mstr = mil.str();
    bool ok = true;
    ok = ok && write_bytes_fd(tmp_mlc + "/coremldata.bin", coremldata_bytes.data(), coremldata_bytes.size());
    ok = ok && write_bytes_fd(tmp_mlc + "/model.mil", mstr.data(), mstr.size());
    ok = ok && ws.bw.write_to(tmp_mlc + "/weights/weight.bin");
    ok = ok && write_npy_f16(tmp_inv1, ws.inv1_f16);

    if (!ok) {
        std::error_code ec_rm;
        fs::remove_all(tmp_mlc, ec_rm);
        fs::remove(tmp_inv1, ec_rm);
        return false;
    }

    // Step 1: move any existing mlc_path aside, so that it is never paired with the new inv1.
    bool had_old_mlc = false;
    {
        std::error_code ec_ex;
        if (fs::exists(mlc_path, ec_ex) && !ec_ex) {
            fs::rename(mlc_path, bak_mlc, ec);
            if (ec) {
                std::error_code ec_rm;
                fs::remove_all(tmp_mlc, ec_rm);
                fs::remove(tmp_inv1, ec_rm);
                return false;
            }
            had_old_mlc = true;
        }
    }

    // Step 2: rename the new inv1 into place.
    fs::rename(tmp_inv1, inv1_path, ec);
    if (ec) {
        std::error_code ec_rb;
        if (had_old_mlc) fs::rename(bak_mlc, mlc_path, ec_rb);
        fs::remove_all(tmp_mlc, ec_rb);
        fs::remove(tmp_inv1, ec_rb);
        return false;
    }

    // Step 3: rename the new bundle into place. Its inv1 is already installed.
    fs::rename(tmp_mlc, mlc_path, ec);
    if (ec) {
        std::error_code ec_rm;
        fs::remove_all(tmp_mlc, ec_rm);
        if (had_old_mlc) fs::remove_all(bak_mlc, ec_rm);
        fs::remove(inv1_path, ec_rm);
        return false;
    }

    tmp_guard.armed = false;
    // Step 4: remove the backup of the replaced bundle.
    if (had_old_mlc) {
        std::error_code ec_rm;
        fs::remove_all(bak_mlc, ec_rm);
    }
    return true;
}

std::string compute_model_fingerprint_shards(const std::string& model_dir,
                                             const std::vector<std::string>& sorted_shards) {
    uint64_t h = 14695981039346656037ull;
    auto hash_file_stat = [&](const std::string& rel, const fs::path& p) {
        h = fnv1a_update(h, rel.data(), rel.size());
        struct stat st{};
        if (::stat(p.c_str(), &st) == 0) {
            uint64_t sz = static_cast<uint64_t>(st.st_size);
            uint64_t sec = static_cast<uint64_t>(st.st_mtimespec.tv_sec);
            uint64_t nsec = static_cast<uint64_t>(st.st_mtimespec.tv_nsec);
            h = fnv1a_update(h, &sz, sizeof(sz));
            h = fnv1a_update(h, &sec, sizeof(sec));
            h = fnv1a_update(h, &nsec, sizeof(nsec));
        }
    };
    fs::path base(model_dir);
    hash_file_stat("config.json", base / "config.json");
    if (fs::is_regular_file(base / "model.safetensors.index.json")) {
        hash_file_stat("model.safetensors.index.json", base / "model.safetensors.index.json");
    }
    for (const auto& rel : sorted_shards) {
        hash_file_stat(rel, base / rel);
    }
    char buf[24];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
    return std::string(buf);
}

std::string compute_model_fingerprint(const std::string& model_dir,
                                      const std::unordered_map<std::string, std::string>& wmap) {
    std::unordered_set<std::string> shard_set;
    for (const auto& kv : wmap) shard_set.insert(kv.second);
    std::vector<std::string> shards(shard_set.begin(), shard_set.end());
    std::sort(shards.begin(), shards.end());
    return compute_model_fingerprint_shards(model_dir, shards);
}

std::string make_build_meta_string(const std::string& canon_model_dir,
                                   const std::string& model_fp,
                                   const std::string& fmt,
                                   const std::string& tag,
                                   int rows, bool conv4d,
                                   uint32_t HID, uint32_t INTER, uint32_t n_sb,
                                   float alpha, float max_sq_scale, bool mse_clip) {
    char num_buf[128];
    std::snprintf(num_buf, sizeof(num_buf), "%.6g|%.6g",
                  static_cast<double>(alpha), static_cast<double>(max_sq_scale));
    std::ostringstream oss;
    oss << "v=2|model=" << canon_model_dir
        << "|fp=" << model_fp
        << "|fmt=" << fmt
        << "|tag=" << tag
        << "|rows=" << rows
        << "|conv4d=" << (conv4d ? 1 : 0)
        << "|hid=" << HID
        << "|inter=" << INTER
        << "|nsb=" << n_sb
        << "|sq=" << num_buf
        << "|mse=" << (mse_clip ? 1 : 0)
        << "|lm_lut=1\n";
    return oss.str();
}

bool layer_cache_valid(const std::string& out_dir, const std::string& tag, int L,
                       size_t exp_coremldata_bytes, size_t min_weight_bytes, size_t min_inv1_bytes) {
    std::string mlc = out_dir + "/L" + std::to_string(L) + "_mlp_p0_" + tag + ".mlmodelc";
    std::string inv = out_dir + "/pieces_inv1_" + tag + "_L" + std::to_string(L) + ".npy";
    std::error_code ec;
    if (!fs::is_directory(mlc, ec) || ec) return false;
    auto check_file = [&](const std::string& p, size_t min_sz, bool exact) -> bool {
        std::error_code ec_f;
        if (!fs::is_regular_file(p, ec_f) || ec_f) return false;
        auto sz = fs::file_size(p, ec_f);
        if (ec_f) return false;
        return exact ? (static_cast<size_t>(sz) == min_sz) : (static_cast<size_t>(sz) >= min_sz);
    };
    return check_file(mlc + "/model.mil", 256u, false) &&
           check_file(mlc + "/coremldata.bin", exp_coremldata_bytes, true) &&
           check_file(mlc + "/weights/weight.bin", min_weight_bytes, false) &&
           check_file(inv, min_inv1_bytes, false);
}

} // namespace

std::string resolve_ane_build_format(const std::string& format) {
    if (format == "hf4" || format == "lut4" || format == "nf4") return format;
    return default_ane_format_for_arch(detect_ane_arch());
}

bool verify_ane_pack_matches_model(const std::string& model_dir,
                                   const std::string& pack_dir,
                                   const std::string& tag,
                                   bool require_meta,
                                   int expected_rows,
                                   int expected_conv4d,
                                   std::string* out_reason) {
    auto fail = [&](const std::string& r) {
        if (out_reason) *out_reason = r;
        return false;
    };
    try {
        std::error_code ec;
        if (pack_dir.empty() || !fs::is_directory(pack_dir, ec) || ec) {
            return fail("pack directory missing");
        }
        if (tag.empty() || !is_safe_tag(tag)) {
            return fail("invalid tag");
        }
        Json cfg = parse_json(read_file_to_string(model_dir + "/config.json"));
        const Json& tc = cfg.contains("text_config") ? cfg["text_config"] : cfg;
        const int64_t hid_i64   = tc["hidden_size"].as_int(0);
        const int64_t inter_i64 = tc["intermediate_size"].as_int(0);
        const int64_t nl_i64    = tc["num_hidden_layers"].as_int(0);
        if (hid_i64 <= 0 || inter_i64 <= 0 || nl_i64 <= 0 || nl_i64 > 4096) {
            return fail("invalid model config dims");
        }
        const uint32_t HID   = static_cast<uint32_t>(hid_i64);
        const uint32_t INTER = static_cast<uint32_t>(inter_i64);
        const int n_layers   = static_cast<int>(nl_i64);
        const size_t min_weight_bytes = (3ull * HID * INTER) / 2ull;

        std::vector<std::string> shards;
        std::string idx_path = model_dir + "/model.safetensors.index.json";
        if (fs::is_regular_file(idx_path, ec) && !ec) {
            Json idx = parse_json(read_file_to_string(idx_path));
            std::unordered_set<std::string> sset;
            for (const auto& kv : idx["weight_map"].as_object()) {
                sset.insert(kv.second.as_string());
            }
            shards.assign(sset.begin(), sset.end());
        } else {
            std::error_code ec_sf;
            for (auto it = fs::directory_iterator(model_dir, ec_sf);
                 !ec_sf && it != fs::directory_iterator(); it.increment(ec_sf)) {
                std::error_code ec_f;
                if (!it->is_regular_file(ec_f) || ec_f) continue;
                std::string fn = it->path().filename().string();
                if (fn.size() > 12u && fn.compare(fn.size() - 12u, 12u, ".safetensors") == 0) {
                    shards.push_back(std::move(fn));
                }
            }
        }
        std::sort(shards.begin(), shards.end());
        const std::string want_fp = compute_model_fingerprint_shards(model_dir, shards);

        const std::string meta_path = pack_dir + "/.ane_build_meta_" + tag;
        std::error_code ec_m;
        const bool has_meta = fs::is_regular_file(meta_path, ec_m) && !ec_m;
        if (!has_meta) {
            if (require_meta) return fail("missing .ane_build_meta_" + tag);
        } else {
            std::ifstream mfs(meta_path, std::ios::binary);
            if (!mfs) return fail("unreadable .ane_build_meta_" + tag);
            std::string line;
            std::getline(mfs, line);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            std::unordered_map<std::string, std::string> kv;
            size_t pos = 0;
            while (pos < line.size()) {
                size_t bar = line.find('|', pos);
                std::string tok = (bar == std::string::npos) ? line.substr(pos) : line.substr(pos, bar - pos);
                size_t eq = tok.find('=');
                if (eq != std::string::npos) {
                    kv[tok.substr(0, eq)] = tok.substr(eq + 1);
                }
                if (bar == std::string::npos) break;
                pos = bar + 1;
            }
            if (kv["fp"] != want_fp) {
                return fail("model fingerprint mismatch (pack=" + kv["fp"] + " vs model=" + want_fp + ")");
            }
            if (kv["hid"] != std::to_string(HID) || kv["inter"] != std::to_string(INTER)) {
                return fail("dims mismatch in .ane_build_meta_" + tag);
            }
            if (kv["tag"] != tag) {
                return fail("tag mismatch in .ane_build_meta_" + tag);
            }
            if (expected_rows > 0 && kv["rows"] != std::to_string(expected_rows)) {
                return fail("rows mismatch (pack=" + kv["rows"] + " vs want=" + std::to_string(expected_rows) + ")");
            }
            if (!kv["rows"].empty() && std::atoi(kv["rows"].c_str()) < 96) {
                return fail("built for " + kv["rows"] + " rows; packs below 96 rows are no longer supported");
            }
            if (expected_conv4d >= 0 && kv["conv4d"] != std::to_string(expected_conv4d ? 1 : 0)) {
                return fail("layout conv4d mismatch in .ane_build_meta_" + tag);
            }
        }

        // Require every layer, so that an interrupted build is not adopted.
        for (int L = 0; L < n_layers; ++L) {
            const std::string mlc = pack_dir + "/L" + std::to_string(L) + "_mlp_p0_" + tag + ".mlmodelc";
            std::error_code ec_l;
            if (!fs::is_directory(mlc, ec_l) || ec_l) {
                return fail("missing layer L" + std::to_string(L) + " bundle");
            }
            if (!fs::is_regular_file(mlc + "/model.mil", ec_l) || ec_l) {
                return fail("missing layer L" + std::to_string(L) + " model.mil");
            }
            auto wsz = fs::file_size(mlc + "/weights/weight.bin", ec_l);
            if (ec_l || static_cast<size_t>(wsz) < min_weight_bytes) {
                return fail("missing/truncated layer L" + std::to_string(L) + " weight.bin");
            }
        }
        return true;
    } catch (const std::exception& e) {
        return fail(e.what());
    } catch (...) {
        return fail("unknown error verifying ANE pack");
    }
}

std::string default_ane_cache_dir(const std::string& model_dir, const std::string& fmt, int rows, bool conv4d) {
    std::string cleaned = model_dir;
    while (cleaned.size() > 1u && cleaned.back() == '/') cleaned.pop_back();
    std::error_code ec;
    fs::path mp = fs::weakly_canonical(fs::path(cleaned), ec);
    if (ec) mp = fs::path(cleaned).lexically_normal();
    std::string mp_s = mp.string();
    while (mp_s.size() > 1u && mp_s.back() == '/') mp_s.pop_back();
    std::string base = fs::path(mp_s).filename().string();
    if (base.empty() || base == "." || base == "..") base = "model";

    const char* home = std::getenv("HOME");
    std::string root;
    if (home && home[0] != '\0') {
        root = std::string(home) + "/.cache/mometal/ane";
    } else {
        const char* tmpdir = std::getenv("TMPDIR");
        if (tmpdir && tmpdir[0] != '\0') {
            std::string t(tmpdir);
            while (t.size() > 1 && t.back() == '/') t.pop_back();
            root = t + "/mometal-ane";
        } else {
            root = "/tmp/mometal-" + std::to_string(static_cast<unsigned long>(::geteuid())) + "-ane";
            ::mkdir(root.c_str(), 0700);
        }
    }
    std::string dir = root + "/" + base + "-" + fmt;
    if (conv4d) {
        dir += "-r" + std::to_string(rows > 0 ? rows : 256) + "-c4d";
    } else if (rows != 256 && rows > 0) {
        dir += "-r" + std::to_string(rows);
    }
    return dir;
}

AneBuildResult build_ane_mlps_native(const AneBuildOptions& opts) {
    auto t0 = std::chrono::steady_clock::now();
    AneBuildResult res;

    try {
        if (!fs::is_directory(opts.model_dir)) {
            res.error = "Model directory not found: " + opts.model_dir;
            return res;
        }
        if (opts.rows < 96 || (opts.rows % 16) != 0 || opts.rows > 512) {
            res.error = "Invalid ANE rows (expected multiple of 16 in 96..512, default 256): " + std::to_string(opts.rows);
            return res;
        }
        if ((512 % opts.rows) != 0) {
            std::fprintf(stderr,
                         "[ane-build] Warning: non-power-of-two --ane-rows=%d (recommended: 256)\n",
                         opts.rows);
        }
        if (!opts.format.empty() && opts.format != "auto" &&
            opts.format != "hf4" && opts.format != "lut4" && opts.format != "nf4") {
            res.error = "Invalid --format \"" + opts.format + "\" (expected auto, hf4, lut4, or nf4)";
            return res;
        }
        if (!std::isfinite(opts.alpha) || opts.alpha < 0.0f || opts.alpha > 1.0f) {
            res.error = "Invalid --alpha (expected finite value in [0.0, 1.0])";
            return res;
        }
        if (!std::isfinite(opts.max_sq_scale) || opts.max_sq_scale < 1.0f) {
            res.error = "Invalid max_sq_scale (expected finite value >= 1.0)";
            return res;
        }

        std::string fmt = resolve_ane_build_format(opts.format);
        std::string tag = (opts.tag.empty() || opts.tag == "auto") ? fmt : opts.tag;
        if (!is_safe_tag(tag)) {
            res.error = "Invalid unsafe --ane-tag \"" + tag + "\" (expected [A-Za-z0-9._-], no path separators or '..')";
            return res;
        }
        std::string out_dir = opts.out_dir.empty() ? default_ane_cache_dir(opts.model_dir, fmt, opts.rows, opts.conv4d) : opts.out_dir;

        res.format = fmt;
        res.tag = tag;
        res.out_dir = out_dir;

        Json cfg = parse_json(read_file_to_string(opts.model_dir + "/config.json"));
        const Json& tc = cfg.contains("text_config") ? cfg["text_config"] : cfg;
        const Json* qcfg = cfg.contains("quantization") ? &cfg["quantization"]
                         : (tc.contains("quantization") ? &tc["quantization"] : nullptr);
        if (qcfg && qcfg->is_object() && qcfg->contains("bits")) {
            int qbits = static_cast<int>((*qcfg)["bits"].as_int(4));
            if (qbits != 4) {
                res.error = "Unsupported quantized model bits=" + std::to_string(qbits) +
                            " for ANE-Share builder (only 4-bit MLX or unquantized F16/BF16/F32 supported)";
                return res;
            }
        }
        if (tc.contains("hidden_act") && tc["hidden_act"].is_string()) {
            const std::string& act = tc["hidden_act"].as_string();
            if (!act.empty() && act != "silu" && act != "swiglu") {
                res.error = "Unsupported hidden_act=\"" + act + "\" for ANE MLP builder (only silu/swiglu supported)";
                return res;
            }
        }

        const int64_t hid_i64   = tc["hidden_size"].as_int(0);
        const int64_t inter_i64 = tc["intermediate_size"].as_int(0);
        const int64_t nl_i64    = tc["num_hidden_layers"].as_int(0);
        if (hid_i64 <= 0 || hid_i64 > 131072 || inter_i64 <= 0 || inter_i64 > 1048576 || nl_i64 <= 0 || nl_i64 > 4096) {
            res.error = "Invalid or missing MLP config dims in config.json: hidden_size=" + std::to_string(hid_i64) +
                        " intermediate_size=" + std::to_string(inter_i64) +
                        " num_hidden_layers=" + std::to_string(nl_i64);
            return res;
        }
        const uint32_t HID   = static_cast<uint32_t>(hid_i64);
        const uint32_t INTER = static_cast<uint32_t>(inter_i64);
        const int n_layers   = static_cast<int>(nl_i64);

        const uint32_t n_sb = choose_subblocks(INTER);
        if ((HID % 128u) != 0u || n_sb == 0u) {
            res.error = "Unsupported MLP dims for ANE-Share (rows=" + std::to_string(opts.rows) +
                        "): HID=" + std::to_string(HID) + " INTER=" + std::to_string(INTER);
            return res;
        }
        if (fmt == "lut4" && HID >= 8192u) {
            std::fprintf(stderr,
                         "[ane-build] Warning: --format lut4 with HID=%u risks FP16 accumulation overflow before scaling; recommend --format nf4\n",
                         HID);
        }

        std::unordered_map<std::string, std::string> wmap;
        std::string idx_path = opts.model_dir + "/model.safetensors.index.json";
        if (fs::is_regular_file(idx_path)) {
            Json idx = parse_json(read_file_to_string(idx_path));
            for (const auto& kv : idx["weight_map"].as_object()) {
                wmap.emplace(kv.first, kv.second.as_string());
            }
        } else {
            std::vector<std::string> sf_files;
            std::error_code ec_sf;
            for (auto it = fs::directory_iterator(opts.model_dir, ec_sf);
                 !ec_sf && it != fs::directory_iterator(); it.increment(ec_sf)) {
                std::error_code ec_f;
                if (!it->is_regular_file(ec_f) || ec_f) continue;
                std::string fn = it->path().filename().string();
                if (fn.size() > 12u && fn.compare(fn.size() - 12u, 12u, ".safetensors") == 0) {
                    sf_files.push_back(std::move(fn));
                }
            }
            std::sort(sf_files.begin(), sf_files.end());
            if (sf_files.empty()) {
                res.error = "Could not find *.safetensors or model.safetensors.index.json in " + opts.model_dir;
                return res;
            }
            for (const auto& fn : sf_files) {
                RawShard sh;
                if (!sh.open_file(opts.model_dir + "/" + fn)) {
                    res.error = "Could not open safetensors shard " + fn + " in " + opts.model_dir;
                    return res;
                }
                for (const auto& kv : sh.metas) wmap.emplace(kv.first, fn);
            }
        }

        std::string pfx = "language_model.model.";
        if (!wmap.count(pfx + "layers.0.mlp.gate_proj.weight")) {
            if (wmap.count("model.language_model.layers.0.mlp.gate_proj.weight")) {
                pfx = "model.language_model.";
            } else {
                pfx = "model.";
            }
        }

        std::vector<int> layers = parse_layers_spec(opts.layers_spec, n_layers);
        res.total_layers = static_cast<int>(layers.size());

        const uint32_t PW = ((HID + 64u) / 64u) * 64u;
        const std::vector<uint8_t> coremldata_bytes = make_coremldata_bin(opts.rows, static_cast<int>(PW), static_cast<int>(HID), opts.conv4d);
        const size_t min_weight_bytes = (3ull * HID * INTER) / 2ull;
        const size_t min_inv1_bytes   = 64u + static_cast<size_t>(HID) * 2u;

        std::error_code ec_canon;
        fs::path canon_mp = fs::weakly_canonical(fs::path(opts.model_dir), ec_canon);
        const std::string canon_model_dir = ec_canon ? opts.model_dir : canon_mp.string();
        const std::string model_fp = compute_model_fingerprint(opts.model_dir, wmap);
        const std::string expected_meta = make_build_meta_string(
            canon_model_dir, model_fp, fmt, tag, opts.rows, opts.conv4d,
            HID, INTER, n_sb, opts.alpha, opts.max_sq_scale, opts.mse_clip);
        const std::string meta_path = out_dir + "/.ane_build_meta_" + tag;

        auto scan_cache = [&](std::vector<int>& out_todo, int& out_cached, bool& out_meta_match) {
            out_todo.clear();
            out_cached = 0;
            out_meta_match = false;
            std::error_code ec_d;
            if (!fs::is_directory(out_dir, ec_d) || ec_d) {
                out_todo = layers;
                return;
            }
            {
                std::ifstream mfs(meta_path, std::ios::binary);
                if (mfs) {
                    std::ostringstream mss;
                    mss << mfs.rdbuf();
                    out_meta_match = (mss.str() == expected_meta);
                }
            }
            if (!out_meta_match) {
                out_todo = layers;
                return;
            }
            for (int L : layers) {
                if (layer_cache_valid(out_dir, tag, L, coremldata_bytes.size(), min_weight_bytes, min_inv1_bytes)) {
                    ++out_cached;
                } else {
                    out_todo.push_back(L);
                }
            }
        };

        std::error_code ec;
        const bool out_dir_existed = fs::is_directory(out_dir, ec) && !ec;
        if (!out_dir_existed) {
            fs::create_directories(out_dir, ec);
            if (ec) {
                res.error = "Failed to create output directory: " + out_dir;
                return res;
            }
        }
        const bool created_out_dir = !out_dir_existed;

        // Serialize builds that target the same (out_dir, tag). The lock is taken before the cache scan
        // and before the shards are opened.
        AdvisoryFileLock build_lock;
        if (!build_lock.acquire(out_dir + "/.ane_build_lock_" + tag)) {
            if (created_out_dir) {
                std::error_code ec_rm;
                fs::remove(out_dir, ec_rm); // removes it only if empty
            }
            res.error = "Failed acquiring build lock in " + out_dir;
            return res;
        }
        cleanup_stale_tmp_entries(out_dir);

        std::vector<int> todo;
        int cached = 0;
        bool meta_match = false;
        scan_cache(todo, cached, meta_match);
        res.cached_layers = cached;
        if (todo.empty()) {
            res.ok = true;
            res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            return res;
        }

        ShardPool pool;
        if (!pool.load_needed(opts.model_dir, wmap, pfx, todo)) {
            if (created_out_dir) {
                cleanup_stale_tmp_entries(out_dir);
                std::error_code ec_rm;
                fs::remove_all(out_dir, ec_rm); // build_lock is still held
            }
            res.error = "Failed opening safetensors shards in " + opts.model_dir;
            return res;
        }

        // Remove mismatched metadata and the .hwx_manifest_<tag> before writing new layer bundles.
        if (!meta_match) {
            fs::remove(meta_path, ec);
        }
        fs::remove(out_dir + "/.hwx_manifest_" + tag, ec);

        const size_t est_blob_bytes = (3ull * HID * INTER) / 2ull + 2097152ull;
        int hw_thr = static_cast<int>(std::thread::hardware_concurrency());
        int max_auto_workers = std::min<int>(12, std::max<int>(4, hw_thr));
        if (est_blob_bytes > 268435456ull) max_auto_workers = std::min(max_auto_workers, 4);
        int req_workers = (opts.workers > 0) ? opts.workers : max_auto_workers;
        int n_workers = std::max(1, std::min<int>(req_workers, static_cast<int>(todo.size())));

        std::string arch = AneMlpEngine::detect_ane_arch();
        std::fprintf(stderr,
                     "[ane-build] Native C++ NEON streaming builder | ANE=%s | format=%s | tag=%s | layout=%s | rows=%d | dims=(%ux%u, %u sb) | workers=%d | building %zu/%d layers -> %s\n",
                     arch.empty() ? "unknown" : arch.c_str(), fmt.c_str(), tag.c_str(),
                     opts.conv4d ? "conv4d" : "linear2d", opts.rows,
                     HID, INTER, n_sb, n_workers, todo.size(), res.total_layers, out_dir.c_str());

        // Workers take layers from a shared atomic index. ThreadJoinGuard joins them if this scope unwinds.
        std::atomic<size_t> next_todo{0};
        std::atomic<int> done_cnt{0};
        std::atomic<bool> failed{false};
        std::mutex err_mtx;
        std::string err_msg;

        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(n_workers));
        {
            ThreadJoinGuard join_guard{threads, failed, true};
            for (int wi = 0; wi < n_workers; ++wi) {
                threads.emplace_back([&]() {
                    try {
                        WorkerScratch ws;
                        ws.bw.reserve(est_blob_bytes);
                        while (!failed.load(std::memory_order_relaxed)) {
                            size_t ti = next_todo.fetch_add(1);
                            if (ti >= todo.size()) break;
                            int L = todo[ti];
                            bool ok = build_one_layer(
                                pool, wmap, pfx, coremldata_bytes, ws, out_dir, fmt, tag,
                                L, HID, INTER, n_sb, opts.rows, opts.conv4d, opts.alpha, opts.max_sq_scale, opts.mse_clip
                            );
                            if (!ok) {
                                failed.store(true, std::memory_order_relaxed);
                                std::lock_guard<std::mutex> lk(err_mtx);
                                if (err_msg.empty()) err_msg = "Failed building ANE MLP layer L" + std::to_string(L);
                                break;
                            }
                            int c = done_cnt.fetch_add(1) + 1;
                            if (c == static_cast<int>(todo.size()) || (c % 8) == 0) {
                                double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                                std::fprintf(stderr, "[ane-build] %d/%zu layers (%.1fs)\n", c, todo.size(), dt);
                            }
                        }
                    } catch (const std::exception& e) {
                        failed.store(true, std::memory_order_relaxed);
                        std::lock_guard<std::mutex> lk(err_mtx);
                        if (err_msg.empty()) err_msg = std::string("ANE worker exception: ") + e.what();
                    } catch (...) {
                        failed.store(true, std::memory_order_relaxed);
                        std::lock_guard<std::mutex> lk(err_mtx);
                        if (err_msg.empty()) err_msg = "ANE worker unknown exception";
                    }
                });
            }
            for (auto& th : threads) th.join();
            threads.clear();
            join_guard.dismiss();
        }

        res.built_layers = done_cnt.load();
        res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (failed.load()) {
            // Remove a directory this call created while build_lock is still held, so no other builder
            // races with the removal. ~AdvisoryFileLock() releases the lock on return.
            cleanup_stale_tmp_entries(out_dir);
            if (created_out_dir) {
                std::error_code ec_rm;
                fs::remove_all(out_dir, ec_rm);
            }
            res.error = err_msg.empty() ? "ANE MLP build failed" : err_msg;
            return res;
        }

        // Write the build metadata only when every layer in [0, n_layers) is valid. A partial build such as
        // `--layers 0-7` must not certify layers it did not build.
        bool all_layers_certified = (static_cast<int>(layers.size()) == n_layers);
        if (!all_layers_certified && meta_match) {
            all_layers_certified = true;
            for (int L = 0; L < n_layers; ++L) {
                if (!layer_cache_valid(out_dir, tag, L, coremldata_bytes.size(), min_weight_bytes, min_inv1_bytes)) {
                    all_layers_certified = false;
                    break;
                }
            }
        }
        if (all_layers_certified) {
            const std::string tmp_meta = meta_path + ".tmp." + std::to_string(static_cast<long long>(::getpid())) +
                                         "." + std::to_string(g_tmp_seq.fetch_add(1, std::memory_order_relaxed));
            bool meta_ok = write_bytes_fd(tmp_meta, expected_meta.data(), expected_meta.size());
            if (meta_ok) {
                std::error_code ec_rn;
                fs::rename(tmp_meta, meta_path, ec_rn);
                if (ec_rn) meta_ok = false;
            }
            if (!meta_ok) {
                std::error_code ec_rm;
                fs::remove(tmp_meta, ec_rm);
                res.error = "Failed to write ANE build metadata: " + meta_path;
                return res;
            }
        }

        std::fprintf(stderr, "[ane-build] Built %d layers (+%d cached) in %.2fs -> %s\n",
                     res.built_layers, res.cached_layers, res.elapsed_sec, out_dir.c_str());
        res.ok = true;
        return res;
    } catch (const std::exception& e) {
        res.ok = false;
        res.error = e.what();
        res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return res;
    }
}

// ---------------------------------------------------------------------------
// Linear packs (one conv1x1 per group of weights sharing an input; see ane_builder.hpp)
// ---------------------------------------------------------------------------
namespace {

// 64-bit hash for pack integrity (not cryptographic), the XXH64 construction: four independent multiply-rotate lanes
// over 32-byte stripes, then the tail and a final avalanche.
constexpr uint64_t kH1 = 0x9E3779B185EBCA87ull, kH2 = 0xC2B2AE3D27D4EB4Full, kH3 = 0x165667B19E3779F9ull,
                   kH4 = 0x85EBCA77C2B2AE63ull, kH5 = 0x27D4EB2F165667C5ull;
inline uint64_t rotl64(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
inline uint64_t load64(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}
inline uint64_t hround(uint64_t acc, uint64_t in) { return rotl64(acc + in * kH2, 31) * kH1; }
inline uint64_t hmerge(uint64_t acc, uint64_t v) { return (acc ^ hround(0, v)) * kH1 + kH4; }

uint64_t pack_hash64(const void* data, size_t n, uint64_t seed) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    const uint8_t* const end = p + n;
    uint64_t h;
    if (n >= 32) {
        uint64_t v1 = seed + kH1 + kH2, v2 = seed + kH2, v3 = seed, v4 = seed - kH1;
        for (; p + 32 <= end; p += 32) {
            v1 = hround(v1, load64(p));
            v2 = hround(v2, load64(p + 8));
            v3 = hround(v3, load64(p + 16));
            v4 = hround(v4, load64(p + 24));
        }
        h = rotl64(v1, 1) + rotl64(v2, 7) + rotl64(v3, 12) + rotl64(v4, 18);
        h = hmerge(hmerge(hmerge(hmerge(h, v1), v2), v3), v4);
    } else {
        h = seed + kH5;
    }
    h += n;
    for (; p + 8 <= end; p += 8) h = rotl64(h ^ hround(0, load64(p)), 27) * kH1 + kH4;
    if (p + 4 <= end) {
        uint32_t v;
        std::memcpy(&v, p, 4);
        h = rotl64(h ^ (uint64_t(v) * kH1), 23) * kH2 + kH3;
        p += 4;
    }
    for (; p < end; ++p) h = rotl64(h ^ (uint64_t(*p) * kH5), 11) * kH1;
    h ^= h >> 33;
    h *= kH2;
    h ^= h >> 29;
    h *= kH3;
    h ^= h >> 32;
    return h;
}

constexpr const char* kSumTag = "v2 ";   // mometal.sum: this tag, then 16 hex digits

// The hash of a bundle (mometal.sum): model.mil, coremldata.bin and every byte of weights/weight.bin. weight.bin is
// read and hashed in 2 MB segments on all cores (each segment seeded with its index; pread, which reads a file that is
// not in the page cache about 3x faster than faulting in a mapping), then the parts in order: the two small files'
// hashes, weight.bin's size and its segments' hashes.
bool linear_bundle_sum(const std::string& mlc, std::string& out) {
    std::vector<uint64_t> parts;
    for (const char* f : {"/model.mil", "/coremldata.bin"}) {
        std::ifstream in(mlc + f, std::ios::binary);
        if (!in) return false;
        std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        parts.push_back(pack_hash64(data.data(), data.size(), parts.size()));
    }
    const std::string wpath = mlc + "/weights/weight.bin";
    const int fd = ::open(wpath.c_str(), O_RDONLY);
    if (fd < 0) return false;
    mi::set_fd_nocache(fd);
    struct stat stw{};
    if (::fstat(fd, &stw) != 0 || !S_ISREG(stw.st_mode) || stw.st_size < 0) {
        ::close(fd);
        return false;
    }
    const uint64_t size = static_cast<uint64_t>(stw.st_size);
    parts.push_back(size);
    constexpr uint64_t kSeg = 2ull << 20;
    const size_t nseg = static_cast<size_t>((size + kSeg - 1) / kSeg);
    std::vector<uint64_t> seg(nseg);
    std::vector<uint8_t> buf(static_cast<size_t>(std::min(kSeg, size)));
    bool short_read = false;
    for (size_t i = 0; i < nseg; ++i) {
        const uint64_t at = uint64_t(i) * kSeg;
        const size_t n = static_cast<size_t>(std::min(kSeg, size - at));
        size_t got = 0;
        while (got < n) {
            const ssize_t r = ::pread(fd, buf.data() + got, n - got, static_cast<off_t>(at + got));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) break;
            got += static_cast<size_t>(r);
        }
        if (got != n) {
            short_read = true;
            break;
        }
        seg[i] = pack_hash64(buf.data(), n, i);
    }
    ::close(fd);
    if (short_read) return false;
    parts.insert(parts.end(), seg.begin(), seg.end());
    char hex[17];
    std::snprintf(hex, sizeof(hex), "%016llx",
                  static_cast<unsigned long long>(pack_hash64(parts.data(), parts.size() * sizeof(uint64_t), 0x6d6f6d6574616c32ull)));
    out = std::string(kSumTag) + hex;
    return true;
}

}  // namespace

bool ane_linear_bundle_check(const std::string& mlc, std::string* out_reason) {
    auto fail = [&](const std::string& r) { if (out_reason) *out_reason = r; return false; };
    std::ifstream f(mlc + "/mometal.sum", std::ios::binary);
    if (!f) return fail(mlc + ": no mometal.sum (built before integrity sums, or not by build_ane_linear_packs)");
    std::string want((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (want.rfind(kSumTag, 0) != 0)
        return fail(mlc + ": mometal.sum is from an older build that hashed only samples of weight.bin (rebuild the packs)");
    std::string got;
    if (!linear_bundle_sum(mlc, got)) return fail(mlc + ": unreadable bundle");
    if (got != want) return fail(mlc + ": contents do not match mometal.sum");
    return true;
}

namespace {

std::unordered_map<std::string, std::string> read_weight_map(const std::string& model_dir) {
    std::unordered_map<std::string, std::string> wmap;
    const std::string idx_path = model_dir + "/model.safetensors.index.json";
    if (fs::is_regular_file(idx_path)) {
        Json idx = parse_json(read_file_to_string(idx_path));
        for (const auto& kv : idx["weight_map"].as_object()) wmap.emplace(kv.first, kv.second.as_string());
        return wmap;
    }
    std::vector<std::string> sf_files;
    std::error_code ec;
    for (auto it = fs::directory_iterator(model_dir, ec); !ec && it != fs::directory_iterator(); it.increment(ec)) {
        std::error_code ec_f;
        if (!it->is_regular_file(ec_f) || ec_f) continue;
        std::string fn = it->path().filename().string();
        if (fn.size() > 12u && fn.compare(fn.size() - 12u, 12u, ".safetensors") == 0) sf_files.push_back(std::move(fn));
    }
    std::sort(sf_files.begin(), sf_files.end());
    for (const auto& fn : sf_files) {
        RawShard sh;
        if (!sh.open_file(model_dir + "/" + fn)) throw std::runtime_error("cannot open safetensors shard " + fn);
        for (const auto& kv : sh.metas) wmap.emplace(kv.first, fn);
    }
    return wmap;
}

// The [out, in] shape of a weight in the pool: MLX 4-bit (uint32 [out, in / 8]) or a float matrix.
bool weight_shape(const ShardPool& pool, const std::unordered_map<std::string, std::string>& wmap,
                  const std::string& prefix, uint32_t& out_O, uint32_t& out_K) {
    auto it = wmap.find(prefix + ".weight");
    if (it == wmap.end()) return false;
    const RawShard* sh = pool.get(it->second);
    if (sh == nullptr) return false;
    auto mit = sh->metas.find(prefix + ".weight");
    if (mit == sh->metas.end() || mit->second.shape.size() != 2) return false;
    const int64_t d0 = mit->second.shape[0], d1 = mit->second.shape[1];
    if (d0 <= 0 || d1 <= 0 || d0 > (1 << 24) || d1 > (1 << 24)) return false;
    out_O = static_cast<uint32_t>(d0);
    out_K = static_cast<uint32_t>(mit->second.dtype == DType::U32 ? d1 * 8 : d1);
    return true;
}

std::string linear_meta_string(const std::string& canon_model_dir, const std::string& model_fp, const std::string& fmt,
                               int rows, const std::vector<AneLinearPack>& packs) {
    uint64_t h = 14695981039346656037ull;
    for (const auto& p : packs) {
        h = fnv1a_update(h, p.name.data(), p.name.size());
        for (const auto& t : p.tensors) h = fnv1a_update(h, t.data(), t.size());
        h = fnv1a_update(h, &p.in, sizeof(p.in));
        if (p.kind != AnePackKind::Linear) {
            const uint8_t k = static_cast<uint8_t>(p.kind);
            h = fnv1a_update(h, &k, sizeof(k));
            h = fnv1a_update(h, &p.mid, sizeof(p.mid));
            // The MIL's activation formulation: packs built with the ANE's own silu are rejected (and rebuilt).
            static const char kSwigluForm[] = "silu=tanh-v2";
            if (p.kind == AnePackKind::SwigluMlp) h = fnv1a_update(h, kSwigluForm, sizeof(kSwigluForm) - 1);
        }
    }
    char hb[24];
    std::snprintf(hb, sizeof(hb), "%016llx", static_cast<unsigned long long>(h));
    std::ostringstream oss;
    oss << "v=1|kind=linear|model=" << canon_model_dir << "|fp=" << model_fp << "|fmt=" << fmt << "|rows=" << rows
        << "|packs=" << packs.size() << "|plan=" << hb << "\n";
    return oss.str();
}

// Encodes one or more stacked weight matrices of shape [O, K] (or column slice [k_start, k_start + k_len)) into f16 or
// per-row i8 (+ f16 scales) blobs.
bool encode_linear_blobs(const ShardPool& pool, const std::unordered_map<std::string, std::string>& wmap,
                         const std::vector<std::string>& tensors, uint32_t O, uint32_t K, bool is_f16,
                         WorkerScratch& ws, BlobWriter& bw, uint64_t& d_off, uint64_t& s_off, std::string& err,
                         uint32_t k_start = 0u, uint32_t k_len = 0u) {
    if (k_len == 0u) k_len = K;
    if (k_start > K || k_len > K - k_start) {
        err = "column slice [" + std::to_string(k_start) + ", +" + std::to_string(k_len) + ") exceeds K=" + std::to_string(K);
        return false;
    }
    std::vector<RawWeightRef> refs(tensors.size());
    uint64_t total_O = 0;
    for (size_t t = 0; t < tensors.size(); ++t) {
        uint32_t o = 0, k = 0;
        if (!weight_shape(pool, wmap, tensors[t], o, k) || k != K ||
            !resolve_weight_ref(pool, wmap, tensors[t], o, k, refs[t])) {
            err = "cannot read " + tensors[t] + " as a [*, " + std::to_string(K) + "] weight";
            return false;
        }
        total_O += o;
    }
    if (total_O != O) {
        err = "row count mismatch (got " + std::to_string(total_O) + ", expected " + std::to_string(O) + ")";
        return false;
    }
    std::vector<uint8_t> data(is_f16 ? size_t(O) * k_len * 2u : size_t(O) * k_len);
    std::vector<uint16_t> scale(is_f16 ? 0u : O);
    ws.row_f32.resize(k_len);
    uint32_t r_out = 0;
    for (const RawWeightRef& ref : refs) {
        for (uint32_t r = 0; r < ref.O; ++r, ++r_out) {
            float mn = 0, mx = 0, mean = 0, rms = 0;
            dequant_row_slice_scaled(ref, r, k_start, k_len, nullptr, 1.0f, ws.row_f32.data(), mn, mx, mean, rms);
            if (is_f16) {
                uint16_t* dst = reinterpret_cast<uint16_t*>(data.data()) + size_t(r_out) * k_len;
                for (uint32_t k = 0; k < k_len; ++k) dst[k] = f32_to_f16_bits(ws.row_f32[k]);
            } else {
                const float amax = std::max(std::fabs(mn), std::fabs(mx));
                const uint16_t sh = scale_to_f16_bits(amax > 0.0f ? amax / 127.0f : 1e-6f);
                const float inv = 1.0f / f16_bits_to_scale(sh);
                scale[r_out] = sh;
                int8_t* dst = reinterpret_cast<int8_t*>(data.data()) + size_t(r_out) * k_len;
                for (uint32_t k = 0; k < k_len; ++k)
                    dst[k] = static_cast<int8_t>(std::clamp(std::nearbyintf(ws.row_f32[k] * inv), -127.0f, 127.0f));
            }
        }
    }
    if (r_out != O) {
        err = "row count mismatch";
        return false;
    }
    constexpr uint32_t kDTypeInt8 = 4u;   // MIL blob storage type
    d_off = bw.add_blob(is_f16 ? BlobWriter::kDTypeFP16 : kDTypeInt8, data.data(), data.size());
    s_off = is_f16 ? 0u : bw.add_blob(BlobWriter::kDTypeFP16, scale.data(), scale.size() * 2u);
    return true;
}

// Writes one pack bundle: model.mil, weights/weight.bin and coremldata.bin, installed by an atomic rename.
bool build_one_linear_pack(const ShardPool& pool, const std::unordered_map<std::string, std::string>& wmap,
                           const AneLinearPack& pk, const std::string& out_dir, const std::string& fmt, int rows,
                           WorkerScratch& ws, std::string& err) {
    const uint32_t K = pk.in, O = pk.out;
    const bool is_f16 = (fmt == "f16");
    auto sh4 = [](uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
        return "[" + std::to_string(a) + ", " + std::to_string(b) + ", " + std::to_string(c) + ", " + std::to_string(d) + "]";
    };
    auto blob = [](uint64_t off) {
        return "BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(" + std::to_string(off) + "))";
    };
    auto emit_w = [&](std::ostringstream& mil, const std::string& var, uint32_t rows_o, uint32_t cols_k, uint64_t doff, uint64_t soff) {
        const std::string ws_sh = sh4(rows_o, cols_k, 1, 1), ps_sh = sh4(rows_o, 1, 1, 1);
        if (is_f16) {
            mil << "            tensor<fp16, " << ws_sh << "> " << var << " = const()[name = string(\"" << var << "\"), val = tensor<fp16, " << ws_sh
                << ">(" << blob(doff) << ")];\n";
        } else {
            mil << "            tensor<fp16, " << ws_sh << "> " << var << " = constexpr_blockwise_shift_scale(data = tensor<int8, " << ws_sh
                << ">(" << blob(doff) << "), scale = tensor<fp16, " << ps_sh << ">(" << blob(soff) << "))[name = string(\"" << var << "\")];\n";
        }
    };

    ws.bw.reset();
    std::ostringstream mil;
    mil << "program(1.3)\n"
        << "[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3600.16.1\"}, {\"coremlc-version\", \"3600.25.2\"}})]\n"
        << "{\n"
        << "    func main<ios18>(tensor<fp16, " << sh4(1, K, 1, uint32_t(rows)) << "> x) {\n"
        << "            tensor<int32, [2]> conv_strides = const()[name = string(\"conv_strides\"), val = tensor<int32, [2]>([1, 1])];\n"
        << "            tensor<int32, [2]> conv_dilations = const()[name = string(\"conv_dilations\"), val = tensor<int32, [2]>([1, 1])];\n"
        << "            tensor<int32, [4]> conv_pad = const()[name = string(\"conv_pad\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
        << "            string conv_pad_type = const()[name = string(\"conv_pad_type\"), val = string(\"valid\")];\n"
        << "            int32 conv_groups = const()[name = string(\"conv_groups\"), val = int32(1)];\n";

    if (pk.kind == AnePackKind::SwigluMlp) {
        const uint32_t M = pk.mid;
        uint64_t gd = 0, gs = 0, ud = 0, us = 0, dd = 0, ds = 0;
        if (!encode_linear_blobs(pool, wmap, {pk.tensors[0]}, M, K, is_f16, ws, ws.bw, gd, gs, err) ||
            !encode_linear_blobs(pool, wmap, {pk.tensors[1]}, M, K, is_f16, ws, ws.bw, ud, us, err) ||
            !encode_linear_blobs(pool, wmap, {pk.tensors[2]}, O, M, is_f16, ws, ws.bw, dd, ds, err)) {
            err = "pack " + pk.name + ": " + err;
            return false;
        }
        emit_w(mil, "w_gate", M, K, gd, gs);
        emit_w(mil, "w_up", M, K, ud, us);
        emit_w(mil, "w_down", O, M, dd, ds);
        const std::string m_sh = sh4(1, M, 1, uint32_t(rows));
        mil << "            tensor<fp16, " << m_sh << "> g = conv(dilations = conv_dilations, groups = conv_groups, pad = conv_pad, "
            << "pad_type = conv_pad_type, strides = conv_strides, weight = w_gate, x = x)[name = string(\"g\")];\n"
            << "            tensor<fp16, " << m_sh << "> u = conv(dilations = conv_dilations, groups = conv_groups, pad = conv_pad, "
            << "pad_type = conv_pad_type, strides = conv_strides, weight = w_up, x = x)[name = string(\"u\")];\n"
            // silu(g) = g sigmoid(g) = g/2 + g/2 tanh(g/2): the ANE's silu (and sigmoid) lowering is a coarse
            // approximation (about 7e-3 relative L2 error at the MLP output against float, 1e-3 through tanh).
            << "            fp16 hh = const()[name = string(\"hh\"), val = fp16(0.5)];\n"
            << "            tensor<fp16, " << m_sh << "> gh = mul(x = g, y = hh)[name = string(\"gh\")];\n"
            << "            tensor<fp16, " << m_sh << "> th = tanh(x = gh)[name = string(\"th\")];\n"
            << "            tensor<fp16, " << m_sh << "> t1 = mul(x = gh, y = th)[name = string(\"t1\")];\n"
            << "            tensor<fp16, " << m_sh << "> s = add(x = gh, y = t1)[name = string(\"s\")];\n"
            << "            tensor<fp16, " << m_sh << "> act = mul(x = s, y = u)[name = string(\"act\")];\n"
            << "            tensor<fp16, " << sh4(1, O, 1, uint32_t(rows)) << "> y = conv(dilations = conv_dilations, groups = conv_groups, "
            << "pad = conv_pad, pad_type = conv_pad_type, strides = conv_strides, weight = w_down, x = act)[name = string(\"y\")];\n"
            << "        } -> (y);\n"
            << "}\n";
    } else if (K == 4096u) {
        // Split K=4096 into two 2048-channel convs to avoid the M4 ANE power-of-2 SRAM bank-conflict cliff.
        uint64_t d0 = 0, s0 = 0, d1 = 0, s1 = 0;
        if (!encode_linear_blobs(pool, wmap, pk.tensors, O, K, is_f16, ws, ws.bw, d0, s0, err, 0u, 2048u) ||
            !encode_linear_blobs(pool, wmap, pk.tensors, O, K, is_f16, ws, ws.bw, d1, s1, err, 2048u, 2048u)) {
            err = "pack " + pk.name + ": " + err;
            return false;
        }
        emit_w(mil, "w0", O, 2048u, d0, s0);
        emit_w(mil, "w1", O, 2048u, d1, s1);
        const std::string h_sh = sh4(1, 2048u, 1, uint32_t(rows));
        const std::string o_sh = sh4(1, O, 1, uint32_t(rows));
        mil << "            tensor<int32, [4]> b0 = const()[name = string(\"b0\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
            << "            tensor<int32, [4]> b1 = const()[name = string(\"b1\"), val = tensor<int32, [4]>([0, 2048, 0, 0])];\n"
            << "            tensor<int32, [4]> sz = const()[name = string(\"sz\"), val = tensor<int32, [4]>([1, 2048, 1, " << rows << "])];\n"
            << "            tensor<fp16, " << h_sh << "> x0 = slice_by_size(x = x, begin = b0, size = sz)[name = string(\"x0\")];\n"
            << "            tensor<fp16, " << h_sh << "> x1 = slice_by_size(x = x, begin = b1, size = sz)[name = string(\"x1\")];\n"
            << "            tensor<fp16, " << o_sh << "> y0 = conv(dilations = conv_dilations, groups = conv_groups, pad = conv_pad, "
            << "pad_type = conv_pad_type, strides = conv_strides, weight = w0, x = x0)[name = string(\"y0\")];\n"
            << "            tensor<fp16, " << o_sh << "> y1 = conv(dilations = conv_dilations, groups = conv_groups, pad = conv_pad, "
            << "pad_type = conv_pad_type, strides = conv_strides, weight = w1, x = x1)[name = string(\"y1\")];\n"
            << "            tensor<fp16, " << o_sh << "> y = add(x = y0, y = y1)[name = string(\"y\")];\n"
            << "        } -> (y);\n"
            << "}\n";
    } else {
        uint64_t d_off = 0, s_off = 0;
        if (!encode_linear_blobs(pool, wmap, pk.tensors, O, K, is_f16, ws, ws.bw, d_off, s_off, err)) {
            err = "pack " + pk.name + ": " + err;
            return false;
        }
        emit_w(mil, "linear_0_weight", O, K, d_off, s_off);
        mil << "            tensor<fp16, " << sh4(1, O, 1, uint32_t(rows)) << "> y = conv(dilations = conv_dilations, groups = conv_groups, "
            << "pad = conv_pad, pad_type = conv_pad_type, strides = conv_strides, weight = linear_0_weight, x = x)[name = string(\"y\")];\n"
            << "        } -> (y);\n"
            << "}\n";
    }

    // coremldata.bin: input x [1, K, 1, rows], output y [1, O, 1, rows].
    const std::vector<uint8_t> cmd = make_coremldata_bin_io("x", {1, K, 1, rows}, "y", {1, O, 1, rows});

    const std::string mlc = out_dir + "/" + pk.name + "_" + fmt + ".mlmodelc";
    const std::string uniq = std::to_string(static_cast<long long>(::getpid())) + "." +
                             std::to_string(g_tmp_seq.fetch_add(1, std::memory_order_relaxed));
    const std::string tmp = mlc + ".tmp." + uniq, bak = mlc + ".bak." + uniq;
    struct LinearTmpGuard {
        std::string tmp_dir;
        bool armed = true;
        ~LinearTmpGuard() {
            if (!armed) return;
            std::error_code ec_g;
            fs::remove_all(tmp_dir, ec_g);
        }
    } tmp_guard{tmp, true};
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp + "/weights", ec);
    if (ec) { err = "cannot create " + tmp; return false; }
    const std::string ms = mil.str();
    std::string sum;
    if (!write_bytes_fd(tmp + "/coremldata.bin", cmd.data(), cmd.size()) || !write_bytes_fd(tmp + "/model.mil", ms.data(), ms.size()) ||
        !ws.bw.write_to(tmp + "/weights/weight.bin") || !linear_bundle_sum(tmp, sum) ||
        !write_bytes_fd(tmp + "/mometal.sum", sum.data(), sum.size())) {
        err = "cannot write " + tmp;
        return false;
    }
    bool had_old = false;
    if (fs::exists(mlc, ec)) {
        fs::rename(mlc, bak, ec);
        if (ec) { err = "cannot move " + mlc + " aside"; return false; }
        had_old = true;
    }
    fs::rename(tmp, mlc, ec);
    if (ec) {
        std::error_code ec2;
        if (had_old) fs::rename(bak, mlc, ec2);
        err = "cannot install " + mlc;
        return false;
    }
    tmp_guard.armed = false;
    if (had_old) fs::remove_all(bak, ec);
    return true;
}

// why (optional): what is wrong when it returns false.
bool linear_bundle_present(const std::string& dir, const AneLinearPack& p, const std::string& fmt, std::string* why = nullptr) {
    const std::string mlc = dir + "/" + p.name + "_" + fmt + ".mlmodelc";
    std::error_code ec;
    const uint64_t bpe = (fmt == "f16" ? 2u : 1u);
    const uint64_t min_w = (p.kind == AnePackKind::SwigluMlp)
                               ? (2ull * p.mid * p.in + uint64_t(p.out) * p.mid) * bpe
                               : uint64_t(p.out) * p.in * bpe;
    auto no = [&](const std::string& r) {
        if (why) *why = r;
        return false;
    };
    if (!fs::is_regular_file(mlc + "/model.mil", ec) || !fs::is_regular_file(mlc + "/coremldata.bin", ec))
        return no("missing bundle files in " + mlc);
    const auto sz = fs::file_size(mlc + "/weights/weight.bin", ec);
    if (ec || sz < min_w) return no("missing or truncated " + mlc + "/weights/weight.bin");
    return ane_linear_bundle_check(mlc, why);
}

// Fills in each pack's `out` (and `mid` for SwigluMlp) from the weight shapes.
bool resolve_pack_shapes(const std::string& model_dir, std::vector<AneLinearPack>& packs, ShardPool& pool,
                         const std::unordered_map<std::string, std::string>& wmap, std::string& err) {
    std::vector<std::string> all;
    for (const auto& p : packs) all.insert(all.end(), p.tensors.begin(), p.tensors.end());
    if (!pool.load_tensors(model_dir, wmap, all)) { err = "cannot open the safetensors shards"; return false; }
    for (auto& p : packs) {
        if (p.kind == AnePackKind::SwigluMlp) {
            if (p.tensors.size() != 3) { err = "pack " + p.name + ": SwigluMlp needs 3 tensors"; return false; }
            uint32_t go = 0, gk = 0, uo = 0, uk = 0, do_ = 0, dk = 0;
            if (!weight_shape(pool, wmap, p.tensors[0], go, gk) || !weight_shape(pool, wmap, p.tensors[1], uo, uk) ||
                !weight_shape(pool, wmap, p.tensors[2], do_, dk)) {
                err = "pack " + p.name + ": missing SwigluMlp weight";
                return false;
            }
            if (gk != uk || go != uo || dk != go || gk % 64u != 0u || go % 64u != 0u || do_ == 0) {
                err = "pack " + p.name + ": unsupported SwigluMlp shape";
                return false;
            }
            p.in = gk;
            p.mid = go;
            p.out = do_;
            continue;
        }
        uint64_t total_out = 0;
        for (const auto& t : p.tensors) {
            uint32_t o = 0, k = 0;
            if (!weight_shape(pool, wmap, t, o, k)) { err = "missing weight " + t; return false; }
            if (p.in == 0) p.in = k;
            if (k != p.in) { err = "pack " + p.name + ": " + t + " has " + std::to_string(k) + " inputs, expected " + std::to_string(p.in); return false; }
            total_out += o;
            if (total_out > std::numeric_limits<uint32_t>::max()) {
                err = "pack " + p.name + ": stacked output channels overflow uint32";
                return false;
            }
        }
        p.out = static_cast<uint32_t>(total_out);
        if (p.out == 0 || p.in % 64u != 0u) { err = "pack " + p.name + ": unsupported shape"; return false; }
    }
    return true;
}

}  // namespace

bool is_ane_linear_format(const std::string& f) { return f == "f16" || f == "i8"; }

std::vector<AneLinearPack> qwen4_ane_linear_packs(const std::string& model_dir) {
    std::vector<AneLinearPack> packs;
    Json cfg = parse_json(read_file_to_string(model_dir + "/config.json"));
    const std::string mt = cfg["model_type"].is_string() ? cfg["model_type"].as_string() : "";
    if (mt != "qwen4_moe" && mt != "qwen4_moe_text") return packs;
    const auto wmap = read_weight_map(model_dir);
    const std::string lp = (wmap.count("language_model.model.layers.0.linear_attn.in_proj_qkv.weight") ||
                            wmap.count("language_model.model.layers.0.self_attn.q_proj.weight"))
                               ? "language_model."
                               : "";
    const Json& tc = cfg.contains("text_config") ? cfg["text_config"] : cfg;
    const int n = static_cast<int>(tc["num_hidden_layers"].as_int(0));
    const Json::Array& lt = tc["layer_types"].as_array();
    const int interval = static_cast<int>(tc.contains("full_attention_interval") ? tc["full_attention_interval"].as_int(4) : 4);
    for (int i = 0; i < n; ++i) {
        bool attn = ((i + 1) % std::max(1, interval)) == 0;
        if (static_cast<int>(lt.size()) == n) {
            const std::string& t = lt[static_cast<size_t>(i)].as_string();
            attn = (t == "full_attention" || t == "indexed_attention");
        }
        const std::string p = lp + "model.layers." + std::to_string(i);
        AneLinearPack in;
        in.name = "L" + std::to_string(i) + "_in";
        if (attn) {
            in.tensors = {p + ".self_attn.q_proj", p + ".self_attn.k_proj", p + ".self_attn.v_proj"};
            const std::string idx_t = p + ".self_attn.indexer.index_qk_proj";
            if (wmap.count(idx_t + ".weight")) in.tensors.push_back(idx_t);
        } else {
            in.tensors = {p + ".linear_attn.in_proj_qkv", p + ".linear_attn.in_proj_z"};
        }
        packs.push_back(std::move(in));

        const std::string out_t = attn ? (p + ".self_attn.o_proj") : (p + ".linear_attn.out_proj");
        if (wmap.count(out_t + ".weight")) {
            AneLinearPack op;
            op.name = "L" + std::to_string(i) + "_out";
            op.tensors = {out_t};
            packs.push_back(std::move(op));
        }

        const std::string sh_g = p + ".mlp.shared_expert.gate_proj";
        if (wmap.count(sh_g + ".weight")) {
            AneLinearPack sh;
            sh.name = "L" + std::to_string(i) + "_sh";
            sh.kind = AnePackKind::SwigluMlp;
            sh.tensors = {sh_g, p + ".mlp.shared_expert.up_proj", p + ".mlp.shared_expert.down_proj"};
            packs.push_back(std::move(sh));
        }
    }
    return packs;
}

uint64_t qwen4_ane_linear_pack_bytes(const std::string& model_dir, const std::string& format) {
    try {
        std::vector<AneLinearPack> packs = qwen4_ane_linear_packs(model_dir);
        if (packs.empty() || !is_ane_linear_format(format)) return 0;
        const auto wmap = read_weight_map(model_dir);
        ShardPool pool;
        std::string err;
        if (!resolve_pack_shapes(model_dir, packs, pool, wmap, err)) return 0;
        uint64_t n = 0;
        const bool is_f16 = (format == "f16");
        for (const auto& p : packs) {
            if (p.kind == AnePackKind::SwigluMlp) {
                n += (2ull * p.mid * p.in + uint64_t(p.out) * p.mid) * (is_f16 ? 2u : 1u)
                   + (is_f16 ? 0u : (2ull * p.mid + p.out) * 2u);
            } else {
                n += uint64_t(p.out) * p.in * (is_f16 ? 2u : 1u) + (is_f16 ? 0u : uint64_t(p.out) * 2u);
            }
        }
        return n;
    } catch (const std::exception&) {
        return 0;
    }
}

uint64_t qwen4_wired_weight_bytes(const std::string& model_dir) {
    try {
        const Json cfg = parse_json(read_file_to_string(model_dir + "/config.json"));
        const std::string mt = cfg["model_type"].is_string() ? cfg["model_type"].as_string() : "";
        if (mt != "qwen4_moe" && mt != "qwen4_moe_text") return 0;
        const Json& tc = cfg.contains("text_config") ? cfg["text_config"] : cfg;
        std::vector<std::string> skip = {
            "model.vision_tower.", "model.visual.", "vision_tower.", "visual.",
            "language_model.model.vision_tower.", "language_model.model.visual.",
            "mtp.", "model.mtp.", "language_model.mtp.", "language_model.model.mtp.",
            "model.embed_tokens.", "language_model.model.embed_tokens.",
        };
        if (tc.contains("ple_layer_ids") && tc["ple_layer_ids"].is_array()) {
            for (const Json& v : tc["ple_layer_ids"].as_array()) {
                const int l = static_cast<int>(v.as_int(0)) - 1;
                if (l >= 0) {
                    skip.push_back("model.layers." + std::to_string(l) + ".ple.ple_embedding.");
                    skip.push_back("language_model.model.layers." + std::to_string(l) + ".ple.ple_embedding.");
                }
            }
        }
        auto is_skipped = [&](const std::string& k) -> bool {
            for (const std::string& p : skip)
                if (k.size() >= p.size() && k.compare(0, p.size(), p) == 0) return true;
            return false;
        };
        uint64_t total = 0;
        std::error_code ec;
        for (const auto& entry : fs::directory_iterator(model_dir, ec)) {
            if (ec) break;
            if (entry.path().extension() != ".safetensors") continue;
            std::error_code file_ec;
            if (!fs::is_regular_file(entry.path(), file_ec) || file_ec) continue;
            std::ifstream sf(entry.path(), std::ios::binary);
            if (!sf) continue;
            uint64_t hlen = 0;
            sf.read(reinterpret_cast<char*>(&hlen), 8);
            if (!sf || hlen == 0 || hlen > (64ull << 20)) continue;
            std::string hdr_s(static_cast<size_t>(hlen), '\0');
            sf.read(hdr_s.data(), static_cast<std::streamsize>(hlen));
            if (!sf) continue;
            const Json hdr = parse_json(hdr_s);
            if (!hdr.is_object()) continue;
            for (const auto& [k, info] : hdr.as_object()) {
                if (k == "__metadata__" || is_skipped(k)) continue;
                if (!info.is_object() || !info.contains("data_offsets")) continue;
                const Json& offs = info["data_offsets"];
                if (!offs.is_array() || offs.as_array().size() != 2) continue;
                const int64_t a = offs[0].as_int(-1), b = offs[1].as_int(-1);
                if (a >= 0 && b > a) total += static_cast<uint64_t>(b - a);
            }
        }
        return total;
    } catch (const std::exception&) {
        return 0;
    }
}

std::string default_ane_linear_dir(const std::string& model_dir, const std::string& format, int rows) {
    // The MLP cache path with a "lin-<format>" tag: <root>/<basename>-lin-<format>-r<rows>
    std::string d = default_ane_cache_dir(model_dir, "lin-" + format, rows, /*conv4d=*/false);
    if (rows == 256) d += "-r256";
    return d;
}

bool verify_ane_linear_packs(const AneLinearBuildOptions& opts, const std::string& dir, std::string* out_reason) {
    auto fail = [&](const std::string& r) { if (out_reason) *out_reason = r; return false; };
    try {
        std::error_code ec;
        if (!fs::is_directory(dir, ec)) return fail("pack directory missing");
        if (!is_ane_linear_format(opts.format)) return fail("unknown pack format " + opts.format);
        const auto wmap = read_weight_map(opts.model_dir);
        std::vector<AneLinearPack> packs = opts.packs;
        ShardPool pool;
        std::string err;
        if (!resolve_pack_shapes(opts.model_dir, packs, pool, wmap, err)) return fail(err);
        const std::string meta_path = dir + "/.ane_linear_meta_" + opts.format;
        std::ifstream mf(meta_path, std::ios::binary);
        if (!mf) return fail("missing .ane_linear_meta_" + opts.format);
        std::ostringstream ss;
        ss << mf.rdbuf();
        std::error_code ec_c;
        fs::path canon = fs::weakly_canonical(fs::path(opts.model_dir), ec_c);
        const std::string want = linear_meta_string(ec_c ? opts.model_dir : canon.string(), compute_model_fingerprint(opts.model_dir, wmap),
                                                    opts.format, opts.rows, packs);
        if (ss.str() != want) return fail("build metadata does not match the model, format, rows or pack plan (rebuild with mometal build-ane)");
        const size_t np = packs.size();
        const size_t nw = std::max<size_t>(1, std::min<size_t>(8, np));
        std::atomic<size_t> next{0};
        std::atomic<bool> failed{false};
        std::mutex err_mtx;
        std::string first_why;
        std::vector<std::thread> th;
        th.reserve(nw);
        {
            ThreadJoinGuard guard{th, failed, true};
            for (size_t w = 0; w < nw; ++w) {
                th.emplace_back([&]() {
                    try {
                        for (size_t i; !failed.load(std::memory_order_relaxed) && (i = next.fetch_add(1)) < np;) {
                            std::string why;
                            if (!linear_bundle_present(dir, packs[i], opts.format, &why)) {
                                failed.store(true, std::memory_order_relaxed);
                                std::lock_guard<std::mutex> lk(err_mtx);
                                if (first_why.empty()) first_why = std::move(why);
                                return;
                            }
                        }
                    } catch (const std::exception& e) {
                        failed.store(true, std::memory_order_relaxed);
                        std::lock_guard<std::mutex> lk(err_mtx);
                        if (first_why.empty()) first_why = e.what();
                    } catch (...) {
                        failed.store(true, std::memory_order_relaxed);
                        std::lock_guard<std::mutex> lk(err_mtx);
                        if (first_why.empty()) first_why = "unknown exception verifying ANE linear pack";
                    }
                });
            }
            for (auto& t : th) t.join();
            th.clear();
            guard.dismiss();
        }
        if (failed.load()) return fail(first_why);
        return true;
    } catch (const std::exception& e) {
        return fail(e.what());
    }
}

AneBuildResult build_ane_linear_packs(const AneLinearBuildOptions& opts_in) {
    const auto t0 = std::chrono::steady_clock::now();
    AneBuildResult res;
    try {
        AneLinearBuildOptions opts = opts_in;
        if (!is_ane_linear_format(opts.format)) {
            res.error = "Invalid linear pack format \"" + opts.format + "\" (expected f16 or i8)";
            return res;
        }
        if (opts.rows < 64 || opts.rows > 512 || (opts.rows % 16) != 0) {
            res.error = "Invalid ANE rows for linear packs (expected a multiple of 16 in 64..512): " + std::to_string(opts.rows);
            return res;
        }
        if (opts.packs.empty()) {
            res.error = "No linear packs to build";
            return res;
        }
        const std::string out_dir = opts.out_dir.empty() ? default_ane_linear_dir(opts.model_dir, opts.format, opts.rows) : opts.out_dir;
        res.out_dir = out_dir;
        res.format = opts.format;
        res.tag = opts.format;
        res.total_layers = static_cast<int>(opts.packs.size());

        const auto wmap = read_weight_map(opts.model_dir);
        ShardPool pool;
        std::string err;
        if (!resolve_pack_shapes(opts.model_dir, opts.packs, pool, wmap, err)) {
            res.error = err;
            return res;
        }
        std::error_code ec;
        fs::create_directories(out_dir, ec);
        if (!fs::is_directory(out_dir)) {
            res.error = "Failed to create output directory: " + out_dir;
            return res;
        }
        AdvisoryFileLock lock;
        if (!lock.acquire(out_dir + "/.ane_build_lock_linear_" + opts.format)) {
            res.error = "Failed acquiring build lock in " + out_dir;
            return res;
        }
        cleanup_stale_tmp_entries(out_dir);

        std::error_code ec_c;
        fs::path canon = fs::weakly_canonical(fs::path(opts.model_dir), ec_c);
        const std::string meta = linear_meta_string(ec_c ? opts.model_dir : canon.string(), compute_model_fingerprint(opts.model_dir, wmap),
                                                    opts.format, opts.rows, opts.packs);
        const std::string meta_path = out_dir + "/.ane_linear_meta_" + opts.format;
        bool meta_match = false;
        {
            std::ifstream mf(meta_path, std::ios::binary);
            if (mf) {
                std::ostringstream ss;
                ss << mf.rdbuf();
                meta_match = (ss.str() == meta);
            }
        }
        std::vector<size_t> todo;
        for (size_t i = 0; i < opts.packs.size(); ++i)
            if (!meta_match || !linear_bundle_present(out_dir, opts.packs[i], opts.format)) todo.push_back(i);
        res.cached_layers = static_cast<int>(opts.packs.size() - todo.size());
        if (todo.empty()) {
            res.ok = true;
            res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            return res;
        }
        fs::remove(meta_path, ec);

        const int hw = static_cast<int>(std::thread::hardware_concurrency());
        const int n_workers = std::max(1, std::min<int>(opts.workers > 0 ? opts.workers : std::min(12, std::max(4, hw)),
                                                        static_cast<int>(todo.size())));
        std::fprintf(stderr, "[ane-build] linear packs | format=%s | rows=%d | workers=%d | building %zu/%zu packs -> %s\n",
                     opts.format.c_str(), opts.rows, n_workers, todo.size(), opts.packs.size(), out_dir.c_str());
        std::atomic<size_t> next{0};
        std::atomic<int> done{0};
        std::atomic<bool> failed{false};
        std::mutex err_mtx;
        std::string err_msg;
        std::vector<std::thread> threads;
        {
            ThreadJoinGuard guard{threads, failed, true};
            for (int w = 0; w < n_workers; ++w) {
                threads.emplace_back([&]() {
                    try {
                        WorkerScratch ws;
                        while (!failed.load(std::memory_order_relaxed)) {
                            const size_t ti = next.fetch_add(1);
                            if (ti >= todo.size()) break;
                            std::string e;
                            if (!build_one_linear_pack(pool, wmap, opts.packs[todo[ti]], out_dir, opts.format, opts.rows, ws, e)) {
                                failed.store(true);
                                std::lock_guard<std::mutex> lk(err_mtx);
                                if (err_msg.empty()) err_msg = e;
                                break;
                            }
                            done.fetch_add(1);
                        }
                    } catch (const std::exception& e) {
                        failed.store(true);
                        std::lock_guard<std::mutex> lk(err_mtx);
                        if (err_msg.empty()) err_msg = e.what();
                    } catch (...) {
                        failed.store(true);
                        std::lock_guard<std::mutex> lk(err_mtx);
                        if (err_msg.empty()) err_msg = "unknown exception building ANE linear pack";
                    }
                });
            }
            for (auto& th : threads) th.join();
            threads.clear();
            guard.dismiss();
        }
        res.built_layers = done.load();
        res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (failed.load()) {
            cleanup_stale_tmp_entries(out_dir);
            res.error = err_msg.empty() ? "linear pack build failed" : err_msg;
            return res;
        }
        const std::string tmp_meta = meta_path + ".tmp." + std::to_string(static_cast<long long>(::getpid()));
        bool meta_ok = write_bytes_fd(tmp_meta, meta.data(), meta.size());
        if (meta_ok) {
            std::error_code ec_rn;
            fs::rename(tmp_meta, meta_path, ec_rn);
            if (ec_rn) meta_ok = false;
        }
        if (!meta_ok) {
            std::error_code ec_rm;
            fs::remove(tmp_meta, ec_rm);
            res.error = "Failed to write linear pack metadata: " + meta_path;
            return res;
        }
        std::fprintf(stderr, "[ane-build] Built %d linear packs (+%d cached) in %.2fs -> %s\n", res.built_layers, res.cached_layers,
                     res.elapsed_sec, out_dir.c_str());
        res.ok = true;
        return res;
    } catch (const std::exception& e) {
        res.error = e.what();
        res.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return res;
    }
}

} // namespace mi
