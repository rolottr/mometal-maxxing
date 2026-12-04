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

#include "json.hpp"
#include "kgen_ple.hpp"
#include "metal_bind.hpp"

#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <mach/mach_time.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace q4m {

namespace {

struct QmmParamsHost { uint32_t M, N, K, add_residual; };   // prelude()'s QmmParams
struct PleRtHost { uint32_t M; float eps; uint32_t state_valid; uint32_t pad; };

// The engine's options for generated source (qwen38.mm kgen_compile): relaxed math unless MOMETAL_STRICT_MATH is set.
id<MTLLibrary> compile_library(id<MTLDevice> dev, const std::string& src) {
    MTLCompileOptions* opts = [MTLCompileOptions new];
    if (std::getenv("MOMETAL_STRICT_MATH") != nullptr) {
        opts.mathMode = MTLMathModeSafe;
    } else {
        opts.mathMode = MTLMathModeRelaxed;
        opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
    }
    opts.languageVersion = MTLLanguageVersion3_0;
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:opts error:&err];
    if (lib == nil) throw std::runtime_error(std::string("Ple: kernel compile failed: ") + [[err localizedDescription] UTF8String]);
    return lib;
}

id<MTLComputePipelineState> make_pipeline(id<MTLDevice> dev, id<MTLLibrary> lib, const std::string& name) {
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
    if (fn == nil) throw std::runtime_error("Ple: no kernel " + name);
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) throw std::runtime_error("Ple: pipeline " + name + ": " + [[err localizedDescription] UTF8String]);
    return pso;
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
            std::map<std::string, std::pair<const uint8_t*, mi::Json>> files;   // path -> (data start, header)
            const char* sfx[3] = {".weight", ".scales", ".biases"};
            for (uint32_t h = 0; h < heads; ++h) {
                std::array<Part, 3> parts{};
                for (int k = 0; k < 3; ++k) {
                    const std::string key = table_prefix + std::to_string(h) + sfx[k];
                    const std::string& fname = idx["weight_map"][key].as_string();
                    if (fname.empty() || fname.find('/') != std::string::npos) { close(); return false; }
                    const std::string path = model_dir + "/" + fname;
                    auto it = files.find(path);
                    if (it == files.end()) {
                        const int fd = ::open(path.c_str(), O_RDONLY);
                        if (fd < 0) { close(); return false; }
                        struct stat st{};
                        if (fstat(fd, &st) != 0 || st.st_size < 8) { ::close(fd); close(); return false; }
                        void* p = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_SHARED, fd, 0);
                        ::close(fd);
                        if (p == MAP_FAILED) { close(); return false; }
                        madvise(p, static_cast<size_t>(st.st_size), MADV_RANDOM);
                        maps_.emplace_back(p, static_cast<size_t>(st.st_size));
                        uint64_t hlen = 0;
                        std::memcpy(&hlen, p, 8);
                        if (hlen > static_cast<uint64_t>(st.st_size) - 8) { close(); return false; }
                        const uint8_t* data = static_cast<const uint8_t*>(p) + 8 + hlen;
                        it = files.emplace(path, std::make_pair(data, mi::JsonParser(std::string_view(static_cast<const char*>(p) + 8, hlen)).parse())).first;
                    }
                    const mi::Json& t = it->second.second[key];
                    const int64_t a = t["data_offsets"][0].as_int(-1), b = t["data_offsets"][1].as_int(-1);
                    const size_t rb = (k == 0) ? row_dim / 2 : (row_dim / 64) * 2;   // Q4 words; BF16 scales / biases per group
                    if (a < 0 || b < a) { close(); return false; }
                    parts[k] = Part{it->second.first + a, rb, static_cast<size_t>(b - a)};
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

constexpr uint32_t kSlots = 2;          // staging buffers for the gathered rows: prepare k + 1 may overlap encode k
constexpr uint32_t kGatherRows = 32;    // rows per CPU task of the gather
constexpr uint32_t kMaxRowDim = 256;    // floats per table row the gather's stack scratch holds
constexpr uint32_t kAdviseHereRows = 4; // up to this many rows, prepare issues the read-ahead itself before the gather
constexpr uint32_t kRowInvMax = 8;      // up to this many rows (decode, speculative verify) the projections are row-invariant

}  // namespace

struct Ple::Impl {
    PleConfig c;
    Dims d;
    std::unique_ptr<kgen::PleHash> hash;
    std::vector<std::unique_ptr<mi::CpuMmapQ4Weight>> tables;
    std::vector<mi::CpuMmapQ4Weight*> table_ptrs;   // the same, for the gather tasks
    std::unique_ptr<TableReadahead> readahead;      // null when off or when the tables could not be located
    uint64_t cold_ticks = 0;                        // mach_absolute_time ticks of a row read that took a hard fault
    std::atomic<bool> saw_cold{false};              // the last prepare met a cold row
    uint32_t heads = 0, row_dim = 0, E = 0, C = 0, NS = 0;
    Q4W key, val;
    id<MTLComputePipelineState> pso[kgen::PL_COUNT];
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

    kgen::PleHashConfig hc;
    hc.vocab_size = c.vocab_size;
    hc.ngram_vocab_size_base = c.ngram_vocab_size_base;
    hc.seed = c.seed;
    hc.ngram_size = c.ngram_size;
    hc.heads_per_ngram = c.heads_per_ngram;
    hc.ple_index = c.ple_index;
    hc.eos = c.eos_token_id;
    I.hash = std::make_unique<kgen::PleHash>(hc);
    I.heads = I.hash->heads;
    I.E = c.ple_embed_dim;
    if (I.E % I.heads != 0) throw std::invalid_argument("Ple: ple_embed_dim is not a multiple of the hash head count");
    I.row_dim = I.E / I.heads;
    if (I.row_dim > kMaxRowDim) throw std::invalid_argument("Ple: table rows wider than the gather scratch");
    I.C = d.HC * d.D;
    I.NS = (c.conv_kernel - 1) * c.ngram_size;

    const std::string pre = "model.layers." + std::to_string(c.layer) + ".ple.";
    for (uint32_t h = 0; h < I.heads; ++h) {
        auto t = std::make_unique<mi::CpuMmapQ4Weight>();
        const std::string name = pre + "ple_embedding.ngram_embedding." + std::to_string(h);
        if (!t->open(model_dir, name)) throw std::runtime_error("Ple: cannot open n-gram table " + name + " in " + model_dir);
        if (t->out_dim() != I.hash->sizes[h] || t->in_dim() != I.row_dim)
            throw std::runtime_error("Ple: " + name + " is [" + std::to_string(t->out_dim()) + ", " + std::to_string(t->in_dim()) +
                                     "], the hash expects [" + std::to_string(I.hash->sizes[h]) + ", " + std::to_string(I.row_dim) + "]");
        if (I.hash->sizes[h] > 0x7FFFFFFFull) throw std::runtime_error("Ple: table rows exceed the gather's int row index");
        I.table_ptrs.push_back(t.get());
        I.tables.push_back(std::move(t));
    }

    if (std::getenv("MOMETAL_PLE_NO_READAHEAD") == nullptr) {
        I.readahead = std::make_unique<TableReadahead>();
        if (!I.readahead->open(model_dir, pre + "ple_embedding.ngram_embedding.", I.heads, I.row_dim)) I.readahead.reset();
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

    kgen::PleShape s;
    s.D = d.D;
    s.HC = d.HC;
    s.E = I.E;
    s.taps = c.conv_kernel;
    s.dil = c.ngram_size;
    // The 64-row tiles load weight words in pairs: aligned uint2 loads when the words start 8-byte aligned.
    s.key_a16 = (I.key.w.offset % 8 == 0);
    s.val_a16 = (I.val.w.offset % 8 == 0);
    std::string why;
    const kgen::Library lib = kgen::ple_library(s, &why);
    if (lib.source.empty()) throw std::runtime_error("Ple: unsupported shape: " + why);

    @autoreleasepool {
        id<MTLLibrary> mlib = compile_library(dev, lib.source);
        for (int r = 0; r < kgen::PL_COUNT; ++r) I.pso[r] = make_pipeline(dev, mlib, lib.kernels[r]);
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

void Ple::reset() {
    Impl& I = *impl_;
    I.hist.assign(I.c.ngram_size - 1, static_cast<int64_t>(I.c.eos_token_id));
    I.prepared = false;
    I.prepared_M = 0;
    I.state_valid = false;
    I.marked = false;
    I.keep_n = 0;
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
    const TableReadahead* ra = I.readahead.get();
    const uint32_t heads = I.heads, rd = I.row_dim, E = I.E;
    const uint32_t chunks = (M + kGatherRows - 1) / kGatherRows;
    const uint64_t cold_ticks = I.cold_ticks;
    // After a prepare that met a cold row, advise every row up front (the faults of a row's weight, scales and biases
    // pages then overlap, which is what a 1-row decode step can gain); otherwise only on a task's first cold row.
    const bool advise_all = (ra != nullptr) && I.saw_cold.load(std::memory_order_relaxed);
    I.saw_cold.store(false, std::memory_order_relaxed);
    std::atomic<bool>* saw_cold = &I.saw_cold;
    // A few rows (decode): issue every page's read from here before the tasks start, so all of them are in flight
    // together (advice calls from the tasks serialize behind their page faults).
    const bool advise_here = advise_all && M <= kAdviseHereRows;
    if (advise_here)
        for (uint32_t h = 0; h < heads; ++h) ra->advise(h, rows + static_cast<size_t>(h) * M, M);
    // One task per (chunk of rows, head); the heads of a chunk are adjacent so concurrent tasks read different tables,
    // which keeps several page faults in flight on a cold page cache. A task reads its rows one by one; the first row
    // that takes a hard page fault (longer than cold_ticks) makes it start the reads of all its remaining rows at once.
    // A warm task makes no system call: read-ahead advice costs ~0.3 us per page even when the page is resident.
    dispatch_apply(static_cast<size_t>(chunks) * heads, DISPATCH_APPLY_AUTO, ^(size_t t) {
        const uint32_t h = static_cast<uint32_t>(t % heads), ch = static_cast<uint32_t>(t / heads);
        const uint32_t m0 = ch * kGatherRows, cnt = std::min(kGatherRows, M - m0);
        const int* r = rows + static_cast<size_t>(h) * M + m0;
        float tmp[kMaxRowDim];
        bool advised = (ra == nullptr) || advise_here;
        if (advise_all && !advised) {
            ra->advise(h, r, cnt);
            advised = true;
        }
        bool cold = false;
        for (uint32_t i = 0; i < cnt; ++i) {
            const uint64_t t0 = mach_absolute_time();
            tabs[h]->gather_f32(r + i, 1, tmp);
            if (!cold && mach_absolute_time() - t0 > cold_ticks) {
                cold = true;
                saw_cold->store(true, std::memory_order_relaxed);
            }
            if (cold && !advised && i + 1 < cnt) {
                ra->advise(h, r + i + 1, cnt - i - 1);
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
    const PleRtHost rt{M, I.d.eps, I.state_valid ? 1u : 0u, 0u};

    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];   // h may have been written just before
    auto proj = [&](const Q4W& w, int role1, int role_t, id<MTLBuffer> y, uint32_t N) {
        if (M <= kRowInvMax) {   // row-invariant: chunks of PLE_ROWS_MR rows on one binary (decode, speculative verify)
            const bool key = (role1 == kgen::PL_KEY1);
            for (uint32_t m0 = 0; m0 < M; m0 += kgen::PLE_ROWS_MR) {
                const QmmParamsHost qp{std::min<uint32_t>(kgen::PLE_ROWS_MR, M - m0), N, w.in, 0u};
                const int role = (qp.M == 1u) ? (key ? kgen::PL_KEYR1 : kgen::PL_VALR1) : (key ? kgen::PL_KEYR : kgen::PL_VALR);
                [enc setComputePipelineState:I.pso[role]];
                bind_buffers(enc, {w.w, w.s, w.b, {x, size_t(m0) * w.in * 2u}, {y, size_t(m0) * N * 4u}});
                [enc setBytes:&qp length:sizeof(qp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(N / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            }
        } else if (M <= 4) {
            [enc setComputePipelineState:I.pso[role1 + static_cast<int>(M) - 1]];
            bind_buffers(enc, {w.w, w.s, w.b, x, y});
            [enc dispatchThreadgroups:MTLSizeMake(N / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            const QmmParamsHost qp{M, N, w.in, 0u};
            [enc setComputePipelineState:I.pso[role_t]];
            bind_buffers(enc, {w.w, w.s, w.b, x, y});
            [enc setBytes:&qp length:sizeof(qp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(N / 64, (M + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    };
    proj(I.key, kgen::PL_KEY1, kgen::PL_KEYT, I.key_buf, I.C);
    proj(I.val, kgen::PL_VAL1, kgen::PL_VALT, I.val_buf, I.d.D);
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:I.pso[kgen::PL_GATE]];
    bind_buffers(enc, {I.key_buf, I.val_buf, h, I.wk, I.wq, I.wc, I.sig_buf});
    [enc setBytes:&rt length:sizeof(rt) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(M) * I.d.HC, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(kgen::PLE_GATE_TG, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:I.pso[kgen::PL_CONV]];
    bind_buffers(enc, {h, I.key_buf, I.val_buf, I.sig_buf, I.cw, I.state[I.st_cur], I.state[I.st_cur ^ 1u]});
    [enc setBytes:&rt length:sizeof(rt) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(I.C / kgen::PLE_CONV_TG, M + I.NS, 1)
        threadsPerThreadgroup:MTLSizeMake(kgen::PLE_CONV_TG, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];   // h and the new state, for whatever the caller records next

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
    for (uint32_t i = 0; i < n; ++i) {
        h.erase(h.begin());
        h.push_back(static_cast<int64_t>(I.last_tokens[i]));
    }
    I.hist = h;
    I.keep_n = n;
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
        I.table_ptrs[hd]->gather_f32(&r, 1, tmp);
        __fp16* o = dst + static_cast<size_t>(hd) * I.row_dim;
        for (uint32_t j = 0; j < I.row_dim; ++j) o[j] = static_cast<__fp16>(tmp[j]);
    }
}

void Ple::encode_keep(id<MTLComputeCommandEncoder> enc) {
    Impl& I = *impl_;
    if (I.keep_n == 0) return;
    // Conv state: the conv kernel on the first n rows, from the state before the call (the other buffer) into the
    // current one; its h rows go to a scratch buffer. The conv inputs (key buffer), gate and value rows are the call's.
    if (I.keep_h == nil) {
        I.keep_h = [[enc device] newBufferWithLength:size_t(I.d.max_rows) * I.C * sizeof(float) options:MTLResourceStorageModePrivate];
        if (I.keep_h == nil) throw std::runtime_error("Ple: buffer allocation failed");
    }
    const uint32_t n = I.keep_n;
    const PleRtHost rt{n, I.d.eps, I.mark_valid ? 1u : 0u, 0u};
    [enc setComputePipelineState:I.pso[kgen::PL_CONV]];
    bind_buffers(enc, {I.keep_h, I.key_buf, I.val_buf, I.sig_buf, I.cw, I.state[I.st_cur ^ 1u], I.state[I.st_cur]});
    [enc setBytes:&rt length:sizeof(rt) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(I.C / kgen::PLE_CONV_TG, n + I.NS, 1) threadsPerThreadgroup:MTLSizeMake(kgen::PLE_CONV_TG, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    I.keep_n = 0;
}

}  // namespace q4m
