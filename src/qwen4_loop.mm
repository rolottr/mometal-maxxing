// Qwen4 recurrent-depth loop adapter runtime (see qwen4_loop.hpp and kgen_loop.hpp).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "qwen4_loop.hpp"
#include "qwen4_parts.hpp"
#include "kgen_loop.hpp"
#include "json.hpp"
#include "metal_bind.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <unordered_map>

namespace q4m {

namespace {

constexpr uint32_t kLoopChunkRows = 256u;

struct LoopPrepParamsHost { uint32_t M; float eps; uint32_t mode; uint32_t pad; };
struct LoopProjAParamsHost { uint32_t M; uint32_t K; uint32_t R; uint32_t split_k; };
struct LoopProjBParamsHost { uint32_t M; uint32_t R; uint32_t S; uint32_t pad; };
struct LoopApplyParamsHost { uint32_t M; float eps; uint32_t delta_rms_match; uint32_t pad; };
struct LoopCdParamsHost { uint32_t M; float omega; float eps; uint32_t flags; };

id<MTLLibrary> loop_compile(id<MTLDevice> dev, const std::string& src) {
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
    if (lib == nil)
        throw std::runtime_error(std::string("qwen4 loop kgen compile: ") + [[err localizedDescription] UTF8String]);
    return lib;
}

id<MTLComputePipelineState> loop_pipeline(id<MTLDevice> dev, id<MTLLibrary> lib, const std::string& name, uint32_t imm_mask) {
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
    if (fn == nil) throw std::runtime_error("qwen4 loop kgen: missing kernel " + name);
    MTLComputePipelineDescriptor* desc = [MTLComputePipelineDescriptor new];
    desc.computeFunction = fn;
    desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
    for (uint32_t m = imm_mask, idx = 0; m != 0u; m >>= 1, ++idx)
        if (m & 1u) desc.buffers[idx].mutability = MTLMutabilityImmutable;
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone reflection:nil error:&err];
    if (pso == nil) throw std::runtime_error("qwen4 loop kgen pipeline " + name);
    return pso;
}

inline void loop_barrier(id<MTLComputeCommandEncoder> enc) {
    if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

inline uint32_t ceil_div_u(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

bool is_loop_bundle(const std::filesystem::path& dir) {
    std::error_code ec;
    return std::filesystem::is_directory(dir, ec) && !ec &&
           std::filesystem::is_regular_file(dir / "loop_adapter_mlx.json", ec) && !ec &&
           std::filesystem::is_regular_file(dir / "loop_adapter_mlx.safetensors", ec) && !ec;
}

// Holds either a zero-copy TensorView slice or an owned FP32 Metal buffer (e.g., when folding tanh on load).
struct BufSlice {
    id buf = nil;
    size_t off = 0;
    bool owned = false;
};

BufSlice slice_from_tv(const mi::TensorView& tv) { return BufSlice{tv.buffer, tv.offset, false}; }

BufSlice make_f32_gate(id<MTLDevice> dev, const mi::SafetensorsStore& st, const std::string& base_key,
                       const std::string& tanh_key, bool apply_tanh, bool plus_one_shift, size_t expected_elems) {
    if (!tanh_key.empty() && st.has(tanh_key)) {
        const mi::TensorView tv = st.get(tanh_key);
        if (tv.dtype != mi::DType::F32 || static_cast<size_t>(tv.numel()) != expected_elems)
            throw std::runtime_error("qwen4 loop: unexpected dtype/shape for " + tanh_key);
        return slice_from_tv(tv);
    }
    const mi::TensorView tv = st.get(base_key);
    if (tv.dtype != mi::DType::F32 || static_cast<size_t>(tv.numel()) != expected_elems)
        throw std::runtime_error("qwen4 loop: unexpected dtype/shape for " + base_key);
    if (!apply_tanh) return slice_from_tv(tv);
    id<MTLBuffer> b = [dev newBufferWithLength:expected_elems * sizeof(float) options:MTLResourceStorageModeShared];
    if (b == nil) throw std::runtime_error("qwen4 loop: failed to allocate gate buffer for " + base_key);
    const float* src = reinterpret_cast<const float*>(tv.host_ptr);
    float* dst = static_cast<float*>([b contents]);
    if (plus_one_shift) {
        for (size_t i = 0; i < expected_elems; ++i) dst[i] = 1.0f + std::tanh(src[i] - 1.0f);
    } else {
        for (size_t i = 0; i < expected_elems; ++i) dst[i] = std::tanh(src[i]);
    }
    return BufSlice{b, 0, true};
}

}  // namespace

struct LoopAdapter::Impl {
    LoopConfig cfg;
    bool on = false;
    mi::SafetensorsStore store;
    std::vector<id> owned_bufs;

    // WorkspaceEntry weights
    BufSlice entry_a_t, entry_b_t, entry_norm_a, entry_norm_s;
    struct EntryPass { BufSlice gs_tanh, gm_eff; };
    std::vector<EntryPass> entry_passes;   // indexed by pass_idx - 1

    // CrossPassMixer weights (per layer_idx in cfg.mixer_layers)
    struct MixerPass { BufSlice one_plus_dk_eff, gamma_eff; };
    struct MixerSlot {
        int layer_idx = -1;
        uint32_t rank = 0;
        BufSlice mix_a_t, mix_b_t, norm_w;
        std::vector<MixerPass> passes;     // indexed by pass_idx - 1
    };
    std::vector<MixerSlot> mixers;
    std::unordered_map<int, size_t> mixer_by_layer;

    // Pipelines & scratch buffers
    id<MTLComputePipelineState> pso[kgen::LOOP_COUNT] = {};
    id<MTLBuffer> buf_cat = nil;     // [kLoopChunkRows, 2 * HC * D] bf16 (8 MB)
    id<MTLBuffer> buf_z = nil;       // [kLoopChunkRows, max_rank] bf16
    id<MTLBuffer> buf_part = nil;    // [32, 32, max_rank] f32
    id<MTLBuffer> buf_stats = nil;   // [kLoopChunkRows, HC] float4

    void encode_proj_a(id<MTLComputeCommandEncoder> enc, id x_buf, size_t x_off, const BufSlice& a_t,
                       uint32_t M, uint32_t K, uint32_t R) const {
        const uint32_t split_k = (M <= 8u) ? 64u : ((M <= 32u) ? 16u : 1u);
        const LoopProjAParamsHost p{M, K, R, split_k};
        [enc setComputePipelineState:pso[kgen::LOOP_PROJ_A]];
        bind_buffers(enc, {{x_buf, x_off}, {a_t.buf, a_t.off}, buf_z, buf_part});
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div_u(R, 128u), ceil_div_u(M, 8u), split_k)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        loop_barrier(enc);
        if (split_k > 1u) {
            [enc setComputePipelineState:pso[kgen::LOOP_PROJ_A_REDUCE]];
            bind_buffers(enc, {buf_part, buf_z});
            [enc setBytes:&p length:sizeof(p) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div_u(R, 128u), M, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            loop_barrier(enc);
        }
    }

    void encode_proj_b(id<MTLComputeCommandEncoder> enc, const BufSlice& b_t, uint32_t M, uint32_t R, uint32_t S) const {
        const LoopProjBParamsHost p{M, R, S, 0u};
        [enc setComputePipelineState:pso[kgen::LOOP_PROJ_B]];
        bind_buffers(enc, {buf_z, {b_t.buf, b_t.off}, buf_cat});
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div_u(S, 128u), ceil_div_u(M, 8u), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        loop_barrier(enc);
    }
};

LoopAdapter::LoopAdapter() : impl_(std::make_unique<Impl>()) {}
LoopAdapter::~LoopAdapter() = default;

std::string LoopAdapter::resolve_bundle_dir(const std::string& dir, int desired_depth) {
    namespace fs = std::filesystem;
    if (dir.empty()) return "";
    std::string cleaned = dir;
    while (cleaned.size() > 1 && cleaned.back() == '/') cleaned.pop_back();
    const fs::path root(cleaned);
    if (is_loop_bundle(root)) return root.string();

    std::vector<fs::path> cands;
    if (desired_depth == 2) {
        cands.push_back(root / "mlx" / "default_t2");
        cands.push_back(root / "sushi" / "default_t2");
    } else if (desired_depth >= 3) {
        cands.push_back(root / "mlx" / ("default_t" + std::to_string(desired_depth)));
        cands.push_back(root / "sushi" / ("default_t" + std::to_string(desired_depth)));
    }
    cands.push_back(root / "mlx" / "default_t3");
    cands.push_back(root / "mlx" / "default_t2");
    cands.push_back(root / "sushi" / "default_t3");
    cands.push_back(root / "sushi" / "default_t2");
    cands.push_back(root / "loop");
    for (const fs::path& p : cands) {
        if (is_loop_bundle(p)) return p.string();
    }
    return "";
}

std::string LoopAdapter::find_loop(const std::string& model_dir, int desired_depth) {
    namespace fs = std::filesystem;
    std::error_code ec;
    std::string m = model_dir;
    while (m.size() > 1 && m.back() == '/') m.pop_back();
    if (!m.empty()) {
        if (std::string r = resolve_bundle_dir(m + "/loop", desired_depth); !r.empty()) return r;
        if (std::string r = resolve_bundle_dir(m + "-loop", desired_depth); !r.empty()) return r;
    }
    if (const char* home = std::getenv("HOME")) {
        const fs::path h(home);
        for (const fs::path& p : {h / "models" / "Looped-Qwen4-35B-A3B",
                                  h / "models" / "Qwen4-35B-A3B-Loop"}) {
            if (std::string r = resolve_bundle_dir(p.string(), desired_depth); !r.empty()) return r;
        }
        const fs::path snap_root = h / ".cache" / "huggingface" / "hub" / "models--sliderforthewin--Looped-Qwen4-35B-A3B" / "snapshots";
        if (fs::is_directory(snap_root, ec) && !ec) {
            std::vector<std::pair<fs::file_time_type, fs::path>> snaps;
            for (const auto& e : fs::directory_iterator(snap_root, ec)) {
                if (ec) break;
                if (fs::is_directory(e.path(), ec) && !ec) {
                    std::error_code tec;
                    auto t = fs::last_write_time(e.path(), tec);
                    snaps.push_back({tec ? fs::file_time_type::min() : t, e.path()});
                }
            }
            std::sort(snaps.begin(), snaps.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            for (const auto& s : snaps) {
                if (std::string r = resolve_bundle_dir(s.second.string(), desired_depth); !r.empty()) return r;
            }
        }
    }
    return "";
}

bool LoopAdapter::init(id dev_id, const LoopOptions& opt, const Dims& dims, int num_layers, const std::string& model_dir) {
    Impl& I = *impl_;
    I.on = false;
    if (opt.dir.empty() || opt.dir == "off" || opt.dir == "none" || opt.depth == 1) return false;

    const std::string bundle = (opt.dir == "auto")
        ? find_loop(model_dir, opt.depth)
        : resolve_bundle_dir(opt.dir, opt.depth);
    if (bundle.empty()) {
        if (opt.dir == "auto") {
            std::fprintf(stderr, "[qwen4] Warning: --loop auto found no Qwen4 loop adapter; running stock T=1\n");
            return false;
        }
        throw std::runtime_error("qwen4 loop: no loop_adapter_mlx.{json,safetensors} found in " + opt.dir);
    }

    const mi::Json meta = mi::parse_json(mi::read_file_to_string(bundle + "/loop_adapter_mlx.json"));
    if (!meta.is_object()) throw std::runtime_error("qwen4 loop: invalid loop_adapter_mlx.json in " + bundle);

    LoopConfig& c = I.cfg;
    c.bundle_dir = bundle;
    c.bundle_num_passes = static_cast<int>(meta.contains("num_passes") ? meta["num_passes"].as_int(1) : 1);
    c.core_start = static_cast<int>(meta.contains("core_start") ? meta["core_start"].as_int(12) : 12);
    c.core_end = static_cast<int>(meta.contains("core_end") ? meta["core_end"].as_int(28) : 28);
    c.hc_count = static_cast<uint32_t>(meta.contains("hc_count") ? meta["hc_count"].as_int(4) : 4);
    c.hidden_size = static_cast<uint32_t>(meta.contains("hidden_size") ? meta["hidden_size"].as_int(2048) : 2048);
    auto get_str = [&](const char* k, const char* def) -> std::string {
        return (meta.contains(k) && meta[k].is_string()) ? meta[k].as_string() : std::string(def);
    };
    c.mixer_source = get_str("mixer_source", "core_exit");
    c.s_hat_mode = get_str("s_hat_mode", "rms_match");
    c.delta_rms_match = meta.contains("delta_rms_match") ? meta["delta_rms_match"].as_bool(false) : false;
    c.sushi_compat = meta.contains("sushi_compat") ? meta["sushi_compat"].as_bool(false) : false;
    c.loop_cd_omega = meta.contains("loop_cd_omega") ? static_cast<float>(meta["loop_cd_omega"].as_double(0.0)) : 0.0f;
    c.loop_cd_ref = get_str("loop_cd_ref", "first");
    c.loop_cd_rms_mode = get_str("loop_cd_rms_mode", "per_stream");
    c.loop_cd_rms_match = meta.contains("loop_cd_rms_match") ? meta["loop_cd_rms_match"].as_bool(true) : true;
    c.eps = dims.eps;

    if (opt.depth > 0) c.num_passes = std::min(opt.depth, c.bundle_num_passes);
    else               c.num_passes = c.bundle_num_passes;
    if (c.num_passes <= 1) return false;

    if (!std::isnan(opt.cd_omega)) c.loop_cd_omega = opt.cd_omega;
    if (!opt.cd_ref.empty()) c.loop_cd_ref = opt.cd_ref;

    if (c.hc_count != dims.HC || c.hidden_size != dims.D)
        throw std::runtime_error("qwen4 loop: adapter (hc_count, hidden_size) does not match target Qwen4 model");
    if (c.core_start <= 0 || c.core_start >= c.core_end || c.core_end > num_layers)
        throw std::runtime_error("qwen4 loop: core_start..core_end out of range for model layers");
    if (c.mixer_source != "core_exit")
        throw std::runtime_error("qwen4 loop: unsupported mixer_source '" + c.mixer_source + "' (expected 'core_exit')");
    if (c.s_hat_mode != "rms_match" && c.s_hat_mode != "mul_ref_rms")
        throw std::runtime_error("qwen4 loop: unsupported s_hat_mode '" + c.s_hat_mode + "'");
    if (c.loop_cd_ref != "first" && c.loop_cd_ref != "prev")
        throw std::runtime_error("qwen4 loop: unsupported loop_cd_ref '" + c.loop_cd_ref + "'");
    if (c.loop_cd_rms_mode != "per_stream" && c.loop_cd_rms_mode != "global")
        throw std::runtime_error("qwen4 loop: unsupported loop_cd_rms_mode '" + c.loop_cd_rms_mode + "'");

    c.mixer_layers.clear();
    if (meta.contains("mixer_layers") && meta["mixer_layers"].is_array()) {
        for (const auto& v : meta["mixer_layers"].as_array()) {
            const int lid = static_cast<int>(v.as_int(-1));
            if (lid < c.core_start || lid >= c.core_end)
                throw std::runtime_error("qwen4 loop: mixer layer " + std::to_string(lid) + " outside core");
            c.mixer_layers.push_back(lid);
        }
    }

    id<MTLDevice> dev = (id<MTLDevice>)dev_id;
    I.store.load_file(dev, bundle + "/loop_adapter_mlx.safetensors", /*prefetch_now=*/true, {}, /*allow_unaligned_q4=*/true);

    // Reject non-zero layer LoRA bundles cleanly (pure-recurrence adapters have 0 LoRA pairs).
    if (meta.contains("coda_lora_layers") && meta["coda_lora_layers"].as_int(0) > 0)
        throw std::runtime_error("qwen4 loop: coda LoRA layers are not supported (expected pure-recurrence adapter)");
    for (int lid = c.core_start; lid < c.core_end; ++lid) {
        const std::string pfx = "pass.1.layers." + std::to_string(lid) + ".";
        if (I.store.has(pfx + "self_attn.o_proj.a_t") || I.store.has(pfx + "linear_attn.out_proj.a_t") ||
            I.store.has(pfx + "mlp.shared_expert.down_proj.a_t"))
            throw std::runtime_error("qwen4 loop: core layer LoRA tensors are not supported (expected pure-recurrence adapter)");
    }

    const size_t S = size_t(c.hc_count) * c.hidden_size;
    auto reg_owned = [&](const BufSlice& s) -> BufSlice {
        if (s.owned && s.buf != nil) I.owned_bufs.push_back(s.buf);
        return s;
    };

    // WorkspaceEntry weights
    const mi::TensorView ea = I.store.get("workspace_entry.entry_a_t");
    const mi::TensorView eb = I.store.get("workspace_entry.entry_b_t");
    const mi::TensorView na = I.store.get("workspace_entry.norm_a.weight");
    const mi::TensorView ns = I.store.get("workspace_entry.norm_s.weight");
    if (ea.dtype != mi::DType::BF16 || eb.dtype != mi::DType::BF16 || na.dtype != mi::DType::F32 || ns.dtype != mi::DType::F32)
        throw std::runtime_error("qwen4 loop: workspace_entry tensor dtype mismatch");
    if (ea.shape.size() != 2 || eb.shape.size() != 2 || static_cast<size_t>(ea.shape[0]) != 2u * S ||
        ea.shape[1] != eb.shape[0] || static_cast<size_t>(eb.shape[1]) != S ||
        static_cast<size_t>(na.numel()) != S || static_cast<size_t>(ns.numel()) != S)
        throw std::runtime_error("qwen4 loop: workspace_entry tensor shape mismatch");
    c.entry_rank = static_cast<uint32_t>(ea.shape[1]);
    I.entry_a_t = slice_from_tv(ea);
    I.entry_b_t = slice_from_tv(eb);
    I.entry_norm_a = slice_from_tv(na);
    I.entry_norm_s = slice_from_tv(ns);

    const bool fold_tanh = c.delta_rms_match && !c.sushi_compat;
    I.entry_passes.clear();
    for (int p = 1; p < c.num_passes; ++p) {
        const std::string pfx = "pass." + std::to_string(p) + ".workspace_entry.";
        const mi::TensorView gs = I.store.get(pfx + "gs_tanh");
        if (gs.dtype != mi::DType::F32 || static_cast<size_t>(gs.numel()) != S)
            throw std::runtime_error("qwen4 loop: unexpected gs_tanh for pass " + std::to_string(p));
        Impl::EntryPass ep;
        ep.gs_tanh = slice_from_tv(gs);
        ep.gm_eff = reg_owned(make_f32_gate(dev, I.store, pfx + "gm", c.delta_rms_match ? (pfx + "gm_tanh") : "",
                                            fold_tanh, /*plus_one_shift=*/false, S));
        I.entry_passes.push_back(ep);
    }

    // CrossPassMixer weights
    uint32_t max_rank = c.entry_rank;
    I.mixers.clear();
    I.mixer_by_layer.clear();
    for (int lid : c.mixer_layers) {
        const std::string mpfx = "mixer." + std::to_string(lid) + ".";
        const mi::TensorView ma = I.store.get(mpfx + "mix_a_t");
        const mi::TensorView mb = I.store.get(mpfx + "mix_b_t");
        const mi::TensorView mn = I.store.get(mpfx + "norm.weight");
        if (ma.dtype != mi::DType::BF16 || mb.dtype != mi::DType::BF16 || mn.dtype != mi::DType::F32)
            throw std::runtime_error("qwen4 loop: mixer tensor dtype mismatch at layer " + std::to_string(lid));
        if (ma.shape.size() != 2 || mb.shape.size() != 2 || static_cast<size_t>(ma.shape[0]) != S ||
            ma.shape[1] != mb.shape[0] || static_cast<size_t>(mb.shape[1]) != S || static_cast<size_t>(mn.numel()) != S)
            throw std::runtime_error("qwen4 loop: mixer tensor shape mismatch at layer " + std::to_string(lid));
        Impl::MixerSlot slot;
        slot.layer_idx = lid;
        slot.rank = static_cast<uint32_t>(ma.shape[1]);
        max_rank = std::max(max_rank, slot.rank);
        c.mixer_rank = slot.rank;
        slot.mix_a_t = slice_from_tv(ma);
        slot.mix_b_t = slice_from_tv(mb);
        slot.norm_w = slice_from_tv(mn);
        for (int p = 1; p < c.num_passes; ++p) {
            const std::string ppfx = "pass." + std::to_string(p) + ".mixer." + std::to_string(lid) + ".";
            Impl::MixerPass mp;
            mp.one_plus_dk_eff = reg_owned(make_f32_gate(dev, I.store, ppfx + "one_plus_dkappa",
                                                         c.delta_rms_match ? (ppfx + "one_plus_dkappa_tanh") : "",
                                                         fold_tanh, /*plus_one_shift=*/true, S));
            mp.gamma_eff = reg_owned(make_f32_gate(dev, I.store, ppfx + "gamma",
                                                   c.delta_rms_match ? (ppfx + "gamma_tanh") : "",
                                                   fold_tanh, /*plus_one_shift=*/false, S));
            slot.passes.push_back(mp);
        }
        I.mixer_by_layer[lid] = I.mixers.size();
        I.mixers.push_back(std::move(slot));
    }

    // Compile Metal kernels
    kgen::LoopShape ls{c.hidden_size, c.hc_count};
    std::string why;
    const kgen::Library gen = kgen::loop_library(ls, &why);
    if (gen.source.empty()) throw std::runtime_error("qwen4 loop kgen unsupported: " + why);
    @autoreleasepool {
        id<MTLLibrary> lib = loop_compile(dev, gen.source);
        const uint32_t imm[kgen::LOOP_COUNT] = {0xFu, 0x3u, 0x3u, 0x1u, 0x3u, 0x7Fu, 0x7u, 0x3u};
        for (int r = 0; r < kgen::LOOP_COUNT; ++r)
            I.pso[r] = loop_pipeline(dev, lib, kgen::loop_name(r, ls), imm[r]);
    }

    // Scratch buffers (tiled in chunks of kLoopChunkRows = 256 -> ~8.6 MB total; buf_cat doubles as f32 delta [256, S])
    auto alloc_priv = [&](size_t bytes) {
        id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(bytes, 16u) options:MTLResourceStorageModePrivate];
        if (b == nil) throw std::runtime_error("qwen4 loop: scratch allocation failed");
        I.owned_bufs.push_back(b);
        return b;
    };
    I.buf_cat   = alloc_priv(size_t(kLoopChunkRows) * 2u * S * sizeof(uint16_t));
    I.buf_z     = alloc_priv(size_t(kLoopChunkRows) * max_rank * sizeof(uint16_t));
    I.buf_part  = alloc_priv(size_t(64u) * 8u * max_rank * sizeof(float));
    I.buf_stats = alloc_priv(size_t(kLoopChunkRows) * c.hc_count * 4u * sizeof(float));

    I.on = true;
    std::fprintf(stderr,
                 "[qwen4] Loop adapter loaded from %s: T=%d (core L%d..%d, %zu mixers, rank=%u, delta_rms_match=%d, s_hat=%s, cd_omega=%.2f)\n",
                 bundle.c_str(), c.num_passes, c.core_start, c.core_end - 1, c.mixer_layers.size(),
                 c.entry_rank, c.delta_rms_match ? 1 : 0, c.s_hat_mode.c_str(), c.loop_cd_omega);
    return true;
}

bool LoopAdapter::active() const { return impl_->on; }
const LoopConfig& LoopAdapter::config() const { return impl_->cfg; }
bool LoopAdapter::has_mixer(int layer_idx) const { return impl_->mixer_by_layer.find(layer_idx) != impl_->mixer_by_layer.end(); }

std::vector<id> LoopAdapter::resident_buffers() const {
    const Impl& I = *impl_;
    std::vector<id> out;
    if (!I.on) return out;
    for (id b : I.store.mtl_buffers())
        if (b != nil) out.push_back(b);
    for (id b : I.owned_bufs)
        if (b != nil) out.push_back(b);
    return out;
}

void LoopAdapter::encode_workspace_entry(id enc_id, int pass_idx, id anchor, id s_prev, id h_out, uint32_t M) const {
    const Impl& I = *impl_;
    if (!I.on || M == 0u) return;
    if (pass_idx < 1 || pass_idx >= I.cfg.num_passes)
        throw std::out_of_range("qwen4 loop: invalid pass_idx " + std::to_string(pass_idx));
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const LoopConfig& c = I.cfg;
    const Impl::EntryPass& ep = I.entry_passes[static_cast<size_t>(pass_idx - 1)];
    const uint32_t S = c.hc_count * c.hidden_size;
    const size_t row_bytes = size_t(S) * sizeof(float);
    const uint32_t s_hat_mul = (c.s_hat_mode == "mul_ref_rms") ? 1u : 0u;

    for (uint32_t m0 = 0; m0 < M; m0 += kLoopChunkRows) {
        const uint32_t sub = std::min(kLoopChunkRows, M - m0);
        const size_t off = size_t(m0) * row_bytes;

        const LoopPrepParamsHost pp{sub, c.eps, s_hat_mul, 0u};
        [enc setComputePipelineState:I.pso[kgen::LOOP_ENTRY_PREP]];
        bind_buffers(enc, {{anchor, off}, {s_prev, off}, {I.entry_norm_s.buf, I.entry_norm_s.off},
                               {I.entry_norm_a.buf, I.entry_norm_a.off}, I.buf_cat, I.buf_stats});
        [enc setBytes:&pp length:sizeof(pp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(c.hc_count, sub, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        loop_barrier(enc);

        I.encode_proj_a(enc, I.buf_cat, 0, I.entry_a_t, sub, 2u * S, c.entry_rank);
        I.encode_proj_b(enc, I.entry_b_t, sub, c.entry_rank, S);

        const LoopApplyParamsHost ap{sub, c.eps, c.delta_rms_match ? 1u : 0u, 0u};
        [enc setComputePipelineState:I.pso[kgen::LOOP_ENTRY_APPLY]];
        bind_buffers(enc, {I.buf_cat, {anchor, off}, {s_prev, off},
                               {I.entry_norm_s.buf, I.entry_norm_s.off}, {ep.gs_tanh.buf, ep.gs_tanh.off},
                               {ep.gm_eff.buf, ep.gm_eff.off}, I.buf_stats, {h_out, off}});
        [enc setBytes:&ap length:sizeof(ap) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(c.hc_count, sub, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        loop_barrier(enc);
    }
}

void LoopAdapter::encode_mixer(id enc_id, int pass_idx, int layer_idx, id h_cur, id m_source, uint32_t M) const {
    const Impl& I = *impl_;
    if (!I.on || M == 0u) return;
    auto it = I.mixer_by_layer.find(layer_idx);
    if (it == I.mixer_by_layer.end()) return;
    if (pass_idx < 1 || pass_idx >= I.cfg.num_passes)
        throw std::out_of_range("qwen4 loop: invalid pass_idx " + std::to_string(pass_idx));
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const LoopConfig& c = I.cfg;
    const Impl::MixerSlot& ms = I.mixers[it->second];
    const Impl::MixerPass& mp = ms.passes[static_cast<size_t>(pass_idx - 1)];
    const uint32_t S = c.hc_count * c.hidden_size;
    const size_t row_bytes = size_t(S) * sizeof(float);

    for (uint32_t m0 = 0; m0 < M; m0 += kLoopChunkRows) {
        const uint32_t sub = std::min(kLoopChunkRows, M - m0);
        const size_t off = size_t(m0) * row_bytes;

        const LoopPrepParamsHost pp{sub, c.eps, 0u, 0u};
        [enc setComputePipelineState:I.pso[kgen::LOOP_MIXER_PREP]];
        bind_buffers(enc, {{m_source, off}, {ms.norm_w.buf, ms.norm_w.off}, I.buf_cat});
        [enc setBytes:&pp length:sizeof(pp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(c.hc_count, sub, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        loop_barrier(enc);

        I.encode_proj_a(enc, I.buf_cat, 0, ms.mix_a_t, sub, S, ms.rank);
        I.encode_proj_b(enc, ms.mix_b_t, sub, ms.rank, S);

        const LoopApplyParamsHost ap{sub, c.eps, c.delta_rms_match ? 1u : 0u, 0u};
        [enc setComputePipelineState:I.pso[kgen::LOOP_MIXER_APPLY]];
        bind_buffers(enc, {I.buf_cat,
                               {mp.one_plus_dk_eff.buf, mp.one_plus_dk_eff.off},
                               {mp.gamma_eff.buf, mp.gamma_eff.off}, {h_cur, off}});
        [enc setBytes:&ap length:sizeof(ap) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(c.hc_count, sub, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        loop_barrier(enc);
    }
}

void LoopAdapter::encode_loop_cd(id enc_id, id s_final, id s_ref, id h_out, uint32_t M) const {
    const Impl& I = *impl_;
    if (!I.on || M == 0u || I.cfg.loop_cd_omega == 0.0f) return;
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const LoopConfig& c = I.cfg;
    const bool global_mode = (c.loop_cd_rms_mode == "global");
    const uint32_t flags = (c.loop_cd_rms_match ? 1u : 0u) | (global_mode ? 2u : 0u);
    const LoopCdParamsHost p{M, c.loop_cd_omega, c.eps, flags};
    [enc setComputePipelineState:I.pso[kgen::LOOP_CD]];
    bind_buffers(enc, {s_final, s_ref, h_out});
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(global_mode ? 1u : c.hc_count, M, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    loop_barrier(enc);
}

}  // namespace q4m
