// Qwen4-35B-A3B: the recurrent and attention branches, the Q4 linear layers, the LM head and the model. See qwen4.hpp.
//
// Every kernel here comes from a kgen template, generated at load for the model's shapes:
//   linear   kgen.cpp linear sets (store epilogue) for each (out, in, alignment), kgen_norm ab_proj8/ab_proj16 for the
//            a/b projections (out = Hv), gemv1 with the argmax epilogue for the LM head, kgen_attn argmax2, a row copy
//   gdn      kgen_gdn_rest: prefill prework (conv1d + SiLU, q/k normalize, g and beta) in FP32, conv-state update, the
//            recurrence with an FP32 state (token by token below 64 rows, chunkwise WY in FP32 above), the gated RMSNorm
//            with the sigmoid (or SiLU) gate
//   attn     kgen_attn: Q prep (q_norm, RoPE, gate split) and the split combine; kgen_attn_kv: KV prep into a flat
//            16-bit cache and the flat 24-query-row attention pass (FP32 scores and P V accumulators)
//   qsa      kgen_qsa (src/qwen4_qsa.mm): the indexer prep, scores, top-k and the sparse attention pass
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "qwen4.hpp"

#include "json.hpp"
#include "kgen.hpp"
#include "kgen_attn.hpp"
#include "kgen_ane.hpp"
#include "kgen_attn_kv.hpp"
#include "kgen_gdn_rest.hpp"
#include "kgen_norm.hpp"
#include "kgen_q4dec.hpp"
#include "metal_bind.hpp"
#include "qwen4_ane.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace q4m {

namespace {

// Parameter structs, with the layouts the generated kernels declare (prelude(), gdn_rest_helpers(), attn_structs()).
struct QmmParams { uint32_t M, N, K, add_residual; };
struct GdnPrepRt { uint32_t M, Hk, Dk, Hv, C; float eps; };
struct GdnConvRt { uint32_t M, C; };
struct GdnRecRt { uint32_t M, Hk, Hv, Dk, Dv, C; };
struct GdnNormRt { uint32_t M, Hv, Dv; float eps; };
struct GdnWyRt { uint32_t M, Hk, Hv, Dk, Dv, num_chunks, sr_salt, flags; };
struct FullAttnParams {
    uint32_t M, Hq, Hkv, D, rotary_dim, pos, kv_len;
    float rope_theta, eps, scale;
    uint32_t num_splits;
    int32_t rope_offset;
    uint32_t win_sink, win_recent;
};
struct UnifiedAttnParams {
    uint32_t Q_batch, kv_len, q_start_pos, num_splits;
    float scale_log2;
    uint32_t window_size, sink_tokens, ring_capacity, mask_mode, mask_base_pos, min_q_pos, max_q_pos, use_page_table,
        num_active_pages, page_table_stride, num_q_heads, num_kv_heads, head_dim, flags, pad0;
};
static_assert(sizeof(UnifiedAttnParams) == 80, "UnifiedAttnParams layout");
static_assert(sizeof(FullAttnParams) == 56, "FullAttnParams layout");

constexpr uint32_t UATTN_FLAG_HAS_GATE = 1u << 0, UATTN_FLAG_OUT_F16 = 1u << 1;   // mometal_abi.h; informational here
constexpr uint32_t kMaxSplitSlots = 32768;   // (token, query head, KV split) partials of the attention passes
constexpr uint32_t kG1R = 1, kG1NSG = 4;      // decode GEMV: output rows per simdgroup, simdgroups per threadgroup
constexpr uint32_t kWyMinRows = 64;          // GDN calls with at least this many rows use the chunkwise (WY) recurrence

inline uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }
inline void barrier(id<MTLComputeCommandEncoder> enc) {
    if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

std::string join_src(const std::vector<std::string>& parts) {
    std::string out;
    for (size_t i = 0; i < parts.size(); ++i) out += (i ? "\n\n" : "") + parts[i];
    return out + "\n";
}

inline bool aligned16(const Q4W& w) {
    return (w.w.offset & 15u) == 0u && (w.s.offset & 1u) == 0u && (w.b.offset & 1u) == 0u && (w.in & 31u) == 0u;
}

// dst[i] = src[i] for i < n, float32. Grid n threads, 256 per threadgroup.
std::string copy_f32_kernel(const std::string& name) {
    return "kernel void " + name +
           R"K((const device float* src [[buffer(0)]], device float* dst [[buffer(1)]], constant uint& n [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
    if (i < n) dst[i] = src[i];
})K";
}

id<MTLLibrary> compile_library(id<MTLDevice> dev, const std::string& src, const char* what) {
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
        throw std::runtime_error(std::string("qwen4 kgen ") + what + " compile: " +
                                 (err ? [[err localizedDescription] UTF8String] : "unknown error"));
    return lib;
}

id make_pipeline(id<MTLDevice> dev, id<MTLLibrary> lib, const std::string& name) {
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
    if (fn == nil) throw std::runtime_error("qwen4 kgen: no kernel " + name);
    NSError* err = nil;
    id pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) throw std::runtime_error("qwen4 kgen: pipeline " + name);
    return pso;
}

// The KV split count of an attention pass: a roofline model of the pass and the combine (qwen38.mm choose_split_kv).
uint32_t choose_splits(uint32_t kv_len, uint32_t Q_batch, uint32_t Hq, uint32_t Hkv, uint32_t D, uint32_t gpu_cores, double bw_gbs,
                       uint32_t max_split_slots, uint32_t BQ) {
    const uint32_t BK = 16u;
    const uint32_t gqa = std::max(1u, Hq / std::max(1u, Hkv));
    const uint32_t G_q = Hkv * ((Q_batch * gqa + BQ - 1u) / BQ);
    const uint32_t T = (kv_len + BK - 1u) / BK;
    if (T <= 4u) return 1u;
    const uint32_t S_ws_max = std::max(1u, max_split_slots / std::max(1u, Q_batch * Hq));
    const uint32_t S_hard_max = std::min({128u, S_ws_max, (T + 2u) / 4u});
    if (S_hard_max <= 1u) return 1u;
    const uint32_t target_slots = 4u * std::max(1u, gpu_cores);
    if (G_q >= 2u * target_slots) return 1u;
    const double bytes_kv_total = 2.0 * double(Hkv) * double(kv_len) * double(D) * 2.0;
    const double flops_total = 4.0 * double(Q_batch) * double(Hq) * double(kv_len) * double(D);
    const double bw_bytes_per_us = std::max(50.0, bw_gbs) * 820.0;
    const double alu_flops_per_us = double(std::max(1u, gpu_cores)) * 410.0e3 * 0.55;
    const double T_ideal_us = std::max(bytes_kv_total / bw_bytes_per_us, flops_total / alu_flops_per_us);
    const double bytes_combine_per_s = double(Q_batch) * double(Hq) * (double(D) * 2.0 + 4.0);
    const double bytes_q_per_s = double(Q_batch) * double(Hq) * double(D) * 4.0;
    const uint32_t p2_waves = (Q_batch * Hq + target_slots - 1u) / target_slots;
    uint32_t best_S = 1u;
    double best_cost_us = 1e30, min_ratio = 1e30;
    for (uint32_t S = 1u; S <= S_hard_max; ++S) {
        const uint32_t total_tgs = G_q * S;
        const uint32_t waves = (total_tgs + target_slots - 1u) / target_slots;
        const double eff_waves = double(waves) + 0.06;
        const double ratio = eff_waves / double(S);
        if (S > 1u && ratio >= min_ratio - 1e-12) continue;
        min_ratio = ratio;
        const double eff_parallel = (double(total_tgs) / eff_waves) / double(target_slots);
        const double T_p1_us = T_ideal_us / std::max(0.05, eff_parallel);
        const double split_dram = double(S) * (2.0 * bytes_combine_per_s + bytes_q_per_s);
        const double T_p2_us =
            (S == 1u) ? 0.0 : (5.5 + split_dram / bw_bytes_per_us + double(S) * (0.25 + 0.50 * double(p2_waves)));
        if (T_p1_us + T_p2_us < best_cost_us) {
            best_cost_us = T_p1_us + T_p2_us;
            best_S = S;
        }
    }
    return best_S;
}

}  // namespace

// ------------------------------------------------------------------------------------------------ weights
GdnWeights load_gdn(const mi::SafetensorsStore& st, const std::string& prefix) {
    GdnWeights w;
    w.qkv = load_q4w(st, prefix + ".in_proj_qkv");
    w.z = load_q4w(st, prefix + ".in_proj_z");
    w.a = load_q4w(st, prefix + ".in_proj_a");
    w.b = load_q4w(st, prefix + ".in_proj_b");
    w.out = load_q4w(st, prefix + ".out_proj");
    w.conv_w = st.get(prefix + ".conv1d.weight");
    w.A_log = st.get(prefix + ".A_log");
    w.dt_bias = st.get(prefix + ".dt_bias");
    w.norm = st.get(prefix + ".norm.weight");
    for (const mi::TensorView* t : {&w.conv_w, &w.A_log, &w.dt_bias, &w.norm})
        if (t->dtype != mi::DType::BF16) throw std::runtime_error(prefix + ": conv1d, A_log, dt_bias and norm must be bf16");
    return w;
}

AttnWeights load_attn(const mi::SafetensorsStore& st, const std::string& prefix) {
    AttnWeights w;
    w.q = load_q4w(st, prefix + ".q_proj");
    w.k = load_q4w(st, prefix + ".k_proj");
    w.v = load_q4w(st, prefix + ".v_proj");
    w.o = load_q4w(st, prefix + ".o_proj");
    w.q_norm = st.get(prefix + ".q_norm.weight");
    w.k_norm = st.get(prefix + ".k_norm.weight");
    if (w.q_norm.dtype != mi::DType::BF16 || w.k_norm.dtype != mi::DType::BF16)
        throw std::runtime_error(prefix + ": q_norm and k_norm must be bf16");
    return w;
}

// ------------------------------------------------------------------------------------------------ branches
struct Branches::Impl {
    id<MTLDevice> dev = nil;
    BranchDims d;
    uint32_t gpu_cores = 16;
    double bw_gbs = 200.0;
    struct LinSet {
        uint32_t n = 0, k = 0;
        bool a16 = false;
        __strong id pso[kgen::LIN_COUNT] = {};
        __strong id g1 = nil;   // kgen_q4dec GEMV, one row
    };
    std::vector<LinSet> lins;
    id ab8 = nil, ab16 = nil, head_max = nil, argmax2 = nil, copy = nil;
    uint32_t head_n = 0, head_k = 0;
    id gdn_prework = nil, gdn_conv = nil, gdn_rec = nil, gdn_norm = nil, gdn_wy_factor = nil, gdn_wy_rec = nil;
    id q_prep = nil, combine = nil, kv_prep = nil, attn_2d = nil;
    // Decode: fused GDN core (M <= kDecodeRows), 1-row output projection (D x Hv Dv, also the attention o_proj) with the HC inject.
    id gdn_core = nil, out_inj = nil;
    uint32_t out_inj_n = 0, out_inj_k = 0;
    id tr_h2h = nil, tr_h2f = nil;   // kgen_ane transposes between token-major rows and the ANE's [channel][token] planes
    // Scratch. The attention buffers alias recurrent ones: the two branches never run at the same time.
    id qkv = nil, z = nil, a = nil, b = nil, qkvc = nil, q = nil, k = nil, g = nil, beta = nil, yg = nil, gn = nil;
    id split_o = nil, split_lse = nil, parts = nil, dummy = nil, wy_decay = nil;
    mutable Qsa qsa;   // keeps scratch and pipelines; encode_* run from const paths
    bool has_qsa = false;

    const LinSet& lin(const Q4W& w) const {
        const bool al = aligned16(w);
        for (const LinSet& s : lins)
            if (s.n == w.out && s.k == w.in && s.a16 == al) return s;
        throw std::runtime_error("qwen4: no generated linear kernels for " + std::to_string(w.out) + " x " +
                                 std::to_string(w.in) + (al ? " (aligned)" : " (byte-wise)"));
    }
    id buffer(size_t bytes, bool shared = false) {
        id buf = [dev newBufferWithLength:std::max<size_t>(bytes, 16) options:(shared ? MTLResourceStorageModeShared
                                                                                       : MTLResourceStorageModePrivate)];
        if (buf == nil) throw std::runtime_error("qwen4: buffer allocation of " + std::to_string(bytes) + " bytes failed");
        return buf;
    }
};

Branches::Branches() : impl_(std::make_unique<Impl>()) {}
Branches::~Branches() = default;
const BranchDims& Branches::dims() const { return impl_->d; }

void Branches::init(id<MTLDevice> dev, const BranchDims& d, const std::vector<const Q4W*>& linears, const Q4W* head,
                    int gpu_cores, double bw_gbs) {
    Impl& I = *impl_;
    I.dev = dev;
    I.d = d;
    I.gpu_cores = static_cast<uint32_t>(std::max(1, gpu_cores));
    I.bw_gbs = bw_gbs;
    if (d.conv_kernel != 4) throw std::runtime_error("qwen4: the GDN templates need linear_conv_kernel_dim 4");
    if (d.Dh != 256 || d.rotary_dim % 64 != 0 || d.rotary_dim > d.Dh || d.Hkv == 0 || d.Hq % d.Hkv != 0)
        throw std::runtime_error("qwen4: the attention templates need head_dim 256, rotary_dim a multiple of 64 and Hq % Hkv == 0");
    if (d.max_rows == 0 || d.max_rows % 64u != 0 || d.kv_capacity == 0)
        throw std::runtime_error("qwen4: max_rows must be a positive multiple of 64 and kv_capacity positive");
    const auto t0 = std::chrono::steady_clock::now();

    // Library 1: linear sets, a/b projections, LM head argmax, row copy.
    constexpr uint32_t roles = (1u << kgen::LIN1_ST) | (1u << kgen::LIN2_ST) | (1u << kgen::LIN3_ST) | (1u << kgen::LIN8_ST) |
                               (1u << kgen::LIN16_ST) | (1u << kgen::LIN24_ST) | (1u << kgen::LINT_ST);
    std::vector<kgen::LinearShape> shapes;
    for (const Q4W* w : linears) {
        if (w == nullptr || w->out == 0) continue;
        if (w->experts != 0) throw std::runtime_error("qwen4: Branches::init takes plain matrices, not stacked experts");
        std::string why;
        if (!kgen::linear_supported(w->out, w->in, &why)) continue;   // the a/b projections (out = Hv) have their own kernels
        const bool al = aligned16(*w);
        bool have = false;
        for (const auto& s : shapes) have = have || (s.N == w->out && s.K == w->in && s.a16 == al);
        if (!have) shapes.push_back(kgen::LinearShape{w->out, w->in, al, roles});
    }
    bool mlp_ok = false;
    std::string why_not;
    kgen::Library L1 = kgen::engine_library({}, shapes, d.D, 0u, &mlp_ok, &why_not);   // I = 0: linear sets only
    const std::string ab8_name = "q4_ab8_n" + std::to_string(d.Hv) + "_k" + std::to_string(d.D);
    const std::string ab16_name = "q4_ab16_n" + std::to_string(d.Hv) + "_k" + std::to_string(d.D);
    L1.source += "\n\n" + kgen::ab_proj8(ab8_name, d.Hv, d.D) + "\n\n" + kgen::ab_proj16(ab16_name, d.Hv, d.D) + "\n\n" +
                 kgen::argmax2("q4_argmax2") + "\n\n" + copy_f32_kernel("q4_copy_f32") + "\n\n" +
                 kgen::ane_transpose("q4_ane_tr_h2h", "half", "half") + "\n\n" + kgen::ane_transpose("q4_ane_tr_h2f", "half", "float") +
                 "\n";
    std::string head_name;
    if (head != nullptr) {
        if (head->in != d.D || head->out % 8u != 0u) throw std::runtime_error("qwen4: lm_head must be [V, hidden] with V % 8 == 0");
        I.head_n = head->out;
        I.head_k = head->in;
        head_name = "q4_head_max_n" + std::to_string(head->out) + "_k" + std::to_string(head->in);
        L1.source += "\n\n" + kgen::gemv1(head_name, head->out, head->in, 1, 1, "argmax") + "\n";
    }

    // Library 2: recurrent layer.
    const kgen::GdnRestShape gs{d.Hk, d.Hv, d.Dk, d.Dv, d.conv_kernel};
    std::string why;
    if (!kgen::gdn_rest_supported(gs, &why)) throw std::runtime_error("qwen4: " + why);
    const std::string tag = "k" + std::to_string(d.Hk) + "_v" + std::to_string(d.Hv);
    const std::string n_pre = "q4_gdn_prework_" + tag, n_conv = "q4_gdn_conv_" + tag, n_rec = "q4_gdn_rec_" + tag,
                      n_norm = "q4_gdn_norm_" + tag, n_wyf = "q4_gdn_wy_factor_" + tag, n_wyr = "q4_gdn_wy_rec_" + tag;
    const std::string L2 = join_src({kgen::prelude(), kgen::gdn_rest_helpers(), kgen::gdn_prework_prefill(n_pre, gs, false),
                                            kgen::gdn_conv_update(n_conv, gs),
                                            kgen::gdn_recurrence(n_rec, gs, /*f16=*/false, /*state_f32=*/true),
                                            kgen::gdn_gated_norm(n_norm, gs, /*f16_in=*/false, d.gate_sigmoid ? "sigmoid" : "silu"),
                                            kgen::gdn_wy_factor(n_wyf, gs, /*f32=*/true), kgen::gdn_wy_recurrence(n_wyr, gs, /*f32=*/true)});

    // Library 3: KV prep into the flat 16-bit cache and the flat 24-row attention pass.
    const uint32_t ak_roles = (1u << kgen::AK_KV_PREP_FLAT_SEQ) | (1u << kgen::AK_FLAT_2D);
    const kgen::Library L3 = kgen::attn_kv_library(16, d.Hq, d.Hkv, d.Dh, d.rotary_dim, ak_roles, &why);
    if (L3.source.empty()) throw std::runtime_error("qwen4: attention shape not supported by the generator: " + why);

    // Library 4: Q prep and the split combine.
    const std::string L4 = join_src({kgen::prelude(), kgen::attn_structs(), kgen::attn_q_prep("q4_q_prep", d.Dh, false),
                                            kgen::attn_combine("q4_attn_combine", d.Dh)});

    // Library 5: decode kernels: the fused GDN core (1..kDecodeRows tokens), the 1-row output projection D x (Hv Dv) with
    // the HC inject epilogue, and a 1-row GEMV per linear shape.
    I.out_inj_n = d.D;
    I.out_inj_k = d.Hv * d.Dv;
    std::vector<std::string> l5 = {kgen::prelude(), kgen::gemv_helpers(), kgen::q4d_helpers(),
                                   kgen::q4d_gdn_core("q4d_gdn_core", gs, d.gate_sigmoid),
                                   kgen::q4d_gemv("q4d_out_inj", I.out_inj_n, I.out_inj_k, kG1R, kG1NSG, d.hc)};
    auto g_name = [](uint32_t n, uint32_t k) { return "q4d_g1_n" + std::to_string(n) + "_k" + std::to_string(k); };
    {
        std::vector<std::pair<uint32_t, uint32_t>> nk;
        for (const auto& sh : shapes)
            if (std::find(nk.begin(), nk.end(), std::make_pair(sh.N, sh.K)) == nk.end()) nk.emplace_back(sh.N, sh.K);
        for (const auto& [n, k] : nk) l5.push_back(kgen::q4d_gemv(g_name(n, k), n, k, kG1R, kG1NSG, 0));
    }
    const std::string L5 = join_src(l5);

    @autoreleasepool {
        id<MTLLibrary> lib1 = compile_library(dev, L1.source, "linear");
        for (const auto& s : shapes) {
            Impl::LinSet set;
            set.n = s.N;
            set.k = s.K;
            set.a16 = s.a16;
            for (int r = 0; r < kgen::LIN_COUNT; ++r)
                if ((s.roles >> r) & 1u) set.pso[r] = make_pipeline(dev, lib1, kgen::linear_name(r, s.N, s.K, s.a16));
            I.lins.push_back(set);
        }
        I.ab8 = make_pipeline(dev, lib1, ab8_name);
        I.ab16 = make_pipeline(dev, lib1, ab16_name);
        I.argmax2 = make_pipeline(dev, lib1, "q4_argmax2");
        I.copy = make_pipeline(dev, lib1, "q4_copy_f32");
        I.tr_h2h = make_pipeline(dev, lib1, "q4_ane_tr_h2h");
        I.tr_h2f = make_pipeline(dev, lib1, "q4_ane_tr_h2f");
        if (head != nullptr) I.head_max = make_pipeline(dev, lib1, head_name);

        id<MTLLibrary> lib2 = compile_library(dev, L2, "recurrent layer");
        I.gdn_prework = make_pipeline(dev, lib2, n_pre);
        I.gdn_conv = make_pipeline(dev, lib2, n_conv);
        I.gdn_rec = make_pipeline(dev, lib2, n_rec);
        I.gdn_norm = make_pipeline(dev, lib2, n_norm);
        I.gdn_wy_factor = make_pipeline(dev, lib2, n_wyf);
        I.gdn_wy_rec = make_pipeline(dev, lib2, n_wyr);

        id<MTLLibrary> lib3 = compile_library(dev, L3.source, "attention (flat KV16)");
        auto ak = [&](int role) { return make_pipeline(dev, lib3, kgen::attn_kv_name(role, 16, d.Hq, d.Hkv, d.Dh)); };
        I.kv_prep = ak(kgen::AK_KV_PREP_FLAT_SEQ);
        I.attn_2d = ak(kgen::AK_FLAT_2D);
        if ([(id<MTLComputePipelineState>)I.attn_2d maxTotalThreadsPerThreadgroup] < 192u)
            throw std::runtime_error("qwen4: the attention pass needs 192 threads per threadgroup");

        id<MTLLibrary> lib4 = compile_library(dev, L4, "attention (Q prep, combine)");
        I.q_prep = make_pipeline(dev, lib4, "q4_q_prep");
        I.combine = make_pipeline(dev, lib4, "q4_attn_combine");

        id<MTLLibrary> lib5 = compile_library(dev, L5, "decode");
        I.gdn_core = make_pipeline(dev, lib5, "q4d_gdn_core");
        I.out_inj = make_pipeline(dev, lib5, "q4d_out_inj");
        for (Impl::LinSet& ls : I.lins) ls.g1 = make_pipeline(dev, lib5, g_name(ls.n, ls.k));
        if ([(id<MTLComputePipelineState>)I.gdn_core maxTotalThreadsPerThreadgroup] < 32u * kgen::Q4D_GDN_SG)
            throw std::runtime_error("qwen4: the GDN decode core needs " + std::to_string(32u * kgen::Q4D_GDN_SG) + " threads per threadgroup");
    }
    if (d.qsa) {   // library 6: the QSA indexer and the sparse attention pass
        QsaDims qd = d.qsa_dims;
        qd.D = d.D;
        qd.Hq = d.Hq;
        qd.Hkv = d.Hkv;
        qd.Dh = d.Dh;
        qd.rotary_dim = d.rotary_dim;
        qd.rope_theta = d.rope_theta;
        qd.eps = d.eps;
        qd.max_rows = d.max_rows;
        I.qsa.init(dev, qd);
        I.has_qsa = true;
    }

    // Scratch, for d.max_rows rows.
    const size_t R = d.max_rows, C = d.C(), VD = size_t(d.Hv) * d.Dv, QD = size_t(d.Hq) * d.Dh, KVD = size_t(d.Hkv) * d.Dh;
    // The chunkwise GDN recurrence (encode_gdn, M >= kWyMinRows) keeps its W and U factors (float32 [chunks, Hv, 64, Dk]
    // each) in qkv and its M factor (float32 [chunks, Hv, 64, 64]) in gn: both are sized for that too.
    const size_t R64 = size_t(ceil_div(d.max_rows, 64u)) * 64u;
    const size_t wy_wu = 2 * R64 * d.Hv * d.Dk * 4, wy_m = R64 * d.Hv * 64u * 4;
    I.qkv = I.buffer(std::max(R * std::max<size_t>(C, 2 * QD) * 4, wy_wu));   // also the attention q_proj output [M, 2 Hq Dh]
    I.z = I.buffer(R * std::max(VD, QD) * 4);                // also the attention gate [M, Hq, Dh]
    I.a = I.buffer(R * d.Hv * 4);
    I.b = I.buffer(R * d.Hv * 4);
    I.qkvc = I.buffer(R * C * 4);
    I.q = I.buffer(R * std::max<size_t>(size_t(d.Hk) * d.Dk, KVD) * 4);   // also k_proj output
    I.k = I.buffer(R * std::max<size_t>(size_t(d.Hk) * d.Dk, KVD) * 4);   // also v_proj output
    I.g = I.buffer(R * d.Hv * 4);
    I.beta = I.buffer(R * d.Hv * 4);
    I.yg = I.buffer(R * std::max(VD, QD) * 4);               // also the prepared attention Q [M, Hq, Dh]
    I.gn = I.buffer(std::max(R * std::max(VD, QD) * 2, wy_m));   // also the attention output [M, Hq Dh] (half)
    I.split_o = I.buffer(size_t(kMaxSplitSlots) * d.Dh * 2);
    I.split_lse = I.buffer(size_t(kMaxSplitSlots) * 4);
    I.parts = I.buffer(size_t(std::max(1u, ceil_div(I.head_n, 8u))) * 8);
    I.dummy = I.buffer(256);
    I.wy_decay = I.buffer(size_t(ceil_div(d.max_rows, 64u)) * d.Hv * 132u * 4u);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[qwen4] kgen: %zu linear shapes, recurrent and attention branches%s, generated and compiled in %.0f ms\n",
                 shapes.size(), head != nullptr ? ", LM head" : "", ms);
}

GdnState Branches::new_gdn_state() {
    const BranchDims& d = impl_->d;
    GdnState s;
    s.conv = impl_->buffer(size_t(d.conv_kernel - 1) * d.C() * 4, true);
    s.ssm = impl_->buffer(size_t(d.Hv) * d.Dv * d.Dk * 4, true);
    s.conv_next = impl_->buffer(size_t(d.conv_kernel - 1) * d.C() * 4, true);
    zero(s);
    return s;
}

KvCache Branches::new_kv_cache(uint32_t tokens) {
    const BranchDims& d = impl_->d;
    if (tokens == 0) tokens = d.kv_capacity;
    const size_t bytes = size_t(tokens) * d.Hkv * d.Dh * 2;
    KvCache c;
    c.k = impl_->buffer(bytes, true);
    c.v = impl_->buffer(bytes, true);
    std::memset([(id<MTLBuffer>)c.k contents], 0, bytes);
    std::memset([(id<MTLBuffer>)c.v contents], 0, bytes);
    c.cap = tokens;
    if (impl_->has_qsa) c.idx = impl_->qsa.new_state(tokens);
    return c;
}

void Branches::grow_kv(KvCache& c, uint32_t tokens, uint32_t valid, id blit) {
    const BranchDims& d = impl_->d;
    if (tokens <= c.cap) return;
    const size_t row = size_t(d.Hkv) * d.Dh * 2, bytes = size_t(tokens) * row, keep = size_t(std::min(valid, c.cap)) * row;
    auto grow = [&](id old) {
        id nb = impl_->buffer(bytes, true);
        if (keep > 0)
            [(id<MTLBlitCommandEncoder>)blit copyFromBuffer:(id<MTLBuffer>)old sourceOffset:0 toBuffer:(id<MTLBuffer>)nb
                                          destinationOffset:0 size:keep];
        return nb;
    };
    c.k = grow(c.k);
    c.v = grow(c.v);
    if (impl_->has_qsa) impl_->qsa.grow(c.idx, tokens, valid, blit);
    c.cap = tokens;
}

size_t Branches::kv_bytes(const BranchDims& d, uint32_t tokens) {
    QsaDims qd = d.qsa_dims;
    return size_t(tokens) * d.Hkv * d.Dh * 2u * 2u + (d.qsa ? Qsa::state_bytes(qd, tokens) : 0u);
}

Qsa& Branches::qsa() { return impl_->qsa; }

void Branches::zero(const GdnState& s) {
    for (id b : {s.conv, s.ssm}) std::memset([(id<MTLBuffer>)b contents], 0, [(id<MTLBuffer>)b length]);
}

void Branches::encode_linear(id<MTLComputeCommandEncoder> enc, const Q4W& w, id x, size_t x_off, id y, size_t y_off,
                             uint32_t M) {
    const Impl& I = *impl_;
    const Impl::LinSet& L = I.lin(w);
    const uint32_t N = w.out, K = w.in;
    auto dispatch = [&](int role, uint32_t m, size_t xo, size_t yo, MTLSize grid, MTLSize tg) {
        const QmmParams p{m, N, K, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)L.pso[role]];
        bind_buffers(enc, {w.w, w.s, w.b, {x, xo}, {y, yo}});
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    };
    if (M == 0) return;
    if (M == 1u) {   // kgen_q4dec GEMV
        [enc setComputePipelineState:(id<MTLComputePipelineState>)L.g1];
        bind_buffers(enc, {w.w, w.s, w.b, {x, x_off}, {y, y_off}});
        [enc dispatchThreadgroups:MTLSizeMake(N / (kG1R * kG1NSG), 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * kG1NSG, 1, 1)];
        return;
    }
    if (M <= 8u) {   // qwen38.mm encode_qmm_q4_f16x, store epilogue, no split-K (every Qwen4 linear has K < 6144)
        if ((M == 2u || M == 3u) && (K & 63u) == 0u && (x_off & 15u) == 0u)
            dispatch(M == 2u ? kgen::LIN2_ST : kgen::LIN3_ST, M, x_off, y_off, MTLSizeMake(ceil_div(N, 16u), 1, 1),
                     MTLSizeMake(128, 1, 1));
        else
            dispatch(kgen::LIN8_ST, M, x_off, y_off, MTLSizeMake(ceil_div(N, 32u), 1, 1), MTLSizeMake(256, 1, 1));
        return;
    }
    auto block = [&](uint32_t m, size_t xo, size_t yo) {   // 8/16/24-row blocks
        if (m <= 8u)
            dispatch(kgen::LIN8_ST, m, xo, yo, MTLSizeMake(ceil_div(N, 32u), 1, 1), MTLSizeMake(256, 1, 1));
        else if (m <= 16u || (m >= 25u && m <= 32u))
            dispatch(kgen::LIN16_ST, m, xo, yo, MTLSizeMake(ceil_div(N, 32u), ceil_div(m, 16u), 1), MTLSizeMake(256, 1, 1));
        else
            dispatch(kgen::LIN24_ST, m, xo, yo, MTLSizeMake(ceil_div(N, 16u), ceil_div(m, 24u), 1), MTLSizeMake(256, 1, 1));
    };
    if (M > 64u && (M & 63u) != 0u && (M & 63u) <= 48u) {   // 64-row tiles plus a block for the 1..48-row remainder
        const uint32_t main_m = M & ~63u;
        dispatch(kgen::LINT_ST, main_m, x_off, y_off, MTLSizeMake(ceil_div(N, 64u), main_m / 64u, 1), MTLSizeMake(128, 1, 1));
        block(M - main_m, x_off + size_t(main_m) * K * 2, y_off + size_t(main_m) * N * 4);
        return;
    }
    const bool large_w = uint64_t(N) * uint64_t(K) >= 32ull * 1024ull * 1024ull;
    if (M <= 48u || (M <= 64u && !large_w)) {
        block(M, x_off, y_off);
        return;
    }
    dispatch(kgen::LINT_ST, M, x_off, y_off, MTLSizeMake(ceil_div(N, 64u), ceil_div(M, 64u), 1), MTLSizeMake(128, 1, 1));
}

void Branches::encode_gdn(id<MTLComputeCommandEncoder> enc, const GdnWeights& w, GdnState& s, id x, id y, uint32_t M, id h,
                          id inject) {
    const Impl& I = *impl_;
    const BranchDims& d = I.d;
    if (M == 0 || M > d.max_rows) throw std::runtime_error("qwen4: encode_gdn row count " + std::to_string(M) + " outside 1.." +
                                                           std::to_string(d.max_rows));
    if (w.a.out != d.Hv || w.b.out != d.Hv || w.qkv.out != d.C() || w.z.out != d.Hv * d.Dv || w.out.out != d.D)
        throw std::runtime_error("qwen4: GatedDeltaNet weights do not match the configured shapes");
    if (h != nil && M != 1u) throw std::runtime_error("qwen4: encode_gdn fuses the inject only for one row");

    // Projections: qkv [M, C], z [M, Hv Dv] (float32). With the chunkwise recurrence, z runs alongside the recurrence over
    // the chunks (few threadgroups, one chunk after another) instead of here.
    const bool wy = M >= kWyMinRows;
    encode_linear(enc, w.qkv, x, 0, I.qkv, 0, M);
    if (!wy) encode_linear(enc, w.z, x, 0, I.z, 0, M);
    encode_gdn_core(enc, w, s, x, M, /*z_ready=*/!wy);
    encode_out(enc, w.out, I.gn, y, M, h, inject);
}

void Branches::encode_gdn_core(id<MTLComputeCommandEncoder> enc, const GdnWeights& w, GdnState& s, id x, uint32_t M, bool z_ready) {
    const Impl& I = *impl_;
    const BranchDims& d = I.d;
    const uint32_t C = d.C();
    const bool wy = M >= kWyMinRows;
    if (M <= kDecodeRows && !z_ready) throw std::runtime_error("qwen4: encode_gdn_core needs z for up to kDecodeRows rows");
    {   // a and b [M, Hv] (float32)
        const QmmParams qp{M, d.Hv, d.D, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)(M <= 8u ? I.ab8 : I.ab16)];
        bind_buffers(enc, {w.a.w, w.a.s, w.a.b, w.b.w, w.b.s, w.b.b, x, I.a, I.b});
        [enc setBytes:&qp length:sizeof(qp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(2u * ceil_div(d.Hv, 8u), M <= 8u ? 1u : ceil_div(M, 16u), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    barrier(enc);

    if (M <= kDecodeRows) {   // one dispatch for the core of all M tokens; the new conv taps go to conv_next
        const struct { float eps_qk, eps_norm; uint32_t Dk, Dv, M; } cp{1e-6f / float(d.Dk), d.eps, d.Dk, d.Dv, M};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_core];
        bind_buffers(enc, {I.qkv, w.conv_w, s.conv, s.conv_next, I.a, I.b, w.A_log, w.dt_bias, s.ssm, I.z, w.norm, I.gn});
        [enc setBytes:&cp length:sizeof(cp) atIndex:12];
        [enc dispatchThreadgroups:MTLSizeMake(d.Hv, 1, 1) threadsPerThreadgroup:MTLSizeMake(32u * kgen::Q4D_GDN_SG, 1, 1)];
        std::swap(s.conv, s.conv_next);
        barrier(enc);
        return;
    }

    // conv1d + SiLU over the conv taps, q/k normalized (q times 1/Dk, k times 1/sqrt(Dk): recurrent.py normalize_qk, whose
    // eps 1e-6 is added to sum(x^2), i.e. 1e-6 / Dk on the mean), g = exp(-exp(A_log) softplus(a + dt_bias)), beta =
    // sigmoid(b). V goes to qkvc [M, C] at its channels; q and k to [M, Hk, Dk].
    {
        const GdnPrepRt pp{M, d.Hk, d.Dk, d.Hv, C, 1e-6f / float(d.Dk)};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_prework];
        bind_buffers(enc, {I.qkv, w.conv_w, s.conv});
        bind_buffers(enc, {I.qkvc, I.q, I.k, I.a, I.b, w.A_log, w.dt_bias, I.g, I.beta}, 4);
        [enc setBytes:&pp length:sizeof(pp) atIndex:13];
        [enc dispatchThreadgroups:MTLSizeMake(2u * d.Hk + d.Hv, ceil_div(M, 8u), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    barrier(enc);
    {   // the conv taps after these M rows (the prework read the old ones)
        const GdnConvRt cp{M, C};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_conv];
        bind_buffers(enc, {I.qkv, s.conv});
        [enc setBytes:&cp length:sizeof(cp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(C, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    if (wy) {
        // Chunkwise (extended WY) form, 64-token chunks, all in FP32: the factors of every chunk at once (W = T diag(beta
        // decay) K, U = T diag(beta) V, M = Gamma (*) Q K^T, T = (I + A)^-1), then the chunks in order with the state in
        // registers. W and U take the place of qkv (the conv update above is its last reader), M that of gn (written
        // only by the norm below).
        const uint32_t nc = ceil_div(M, 64u);
        const size_t w_bytes = size_t(nc) * d.Hv * 64u * d.Dk * 4u;
        const GdnWyRt wp{M, d.Hk, d.Hv, d.Dk, d.Dv, nc, 0u, 0u};
        barrier(enc);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_wy_factor];
        bind_buffers(enc, {I.q, I.k, {I.qkvc, size_t(2) * d.Hk * d.Dk * 4u}, I.g, I.beta, I.qkv, {I.qkv, w_bytes}, I.gn, I.wy_decay});
        [enc setBytes:&wp length:sizeof(wp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(d.Hv, nc, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier(enc);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_wy_rec];
        bind_buffers(enc, {I.q, I.k, I.qkv, {I.qkv, w_bytes}, I.gn, I.wy_decay, s.ssm, I.yg, s.ssm});
        [enc setBytes:&wp length:sizeof(wp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(ceil_div(d.Dv, 32u), d.Hv, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (!z_ready) encode_linear(enc, w.z, x, 0, I.z, 0, M);
    } else {   // S = g S; S += k (beta (v - S k))^T; y = S q, token by token, FP32 state
        const GdnRecRt rp{M, d.Hk, d.Hv, d.Dk, d.Dv, C};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_rec];
        bind_buffers(enc, {I.q, I.k, I.qkvc, I.g, I.beta, s.ssm, I.yg});
        [enc setBytes:&rp length:sizeof(rp) atIndex:7];
        [enc setBuffer:(id<MTLBuffer>)s.ssm offset:0 atIndex:8];
        [enc dispatchThreads:MTLSizeMake(32, d.Dv / 4u, d.Hv) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    }
    barrier(enc);
    {   // RMSNormGated: RMSNorm(y) * norm.weight * sigmoid(z) per value head, half [M, Hv Dv]
        const GdnNormRt np{M, d.Hv, d.Dv, d.eps};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_norm];
        bind_buffers(enc, {I.yg, I.z, w.norm, I.gn});
        [enc setBytes:&np length:sizeof(np) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(d.Hv, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    barrier(enc);
}

void Branches::encode_out(id<MTLComputeCommandEncoder> enc, const Q4W& w, id x, id y, uint32_t M, id h, id inject) {
    const Impl& I = *impl_;
    if (h == nil) {
        encode_linear(enc, w, x, 0, y, 0, M);
        return;
    }
    if (w.out != I.out_inj_n || w.in != I.out_inj_k || M != 1u)
        throw std::runtime_error("qwen4: no fused output projection for this shape or row count");
    [enc setComputePipelineState:(id<MTLComputePipelineState>)I.out_inj];
    bind_buffers(enc, {w.w, w.s, w.b, x, y, h, inject});
    [enc dispatchThreadgroups:MTLSizeMake(w.out / (kG1R * kG1NSG), 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * kG1NSG, 1, 1)];
}

void Branches::encode_attn(id<MTLComputeCommandEncoder> enc, const AttnWeights& w, const KvCache& c, id x, id y, uint32_t M,
                           uint32_t pos, id h, id inject) {
    const Impl& I = *impl_;
    const BranchDims& d = I.d;
    if (M == 0 || M > d.max_rows) throw std::runtime_error("qwen4: encode_attn row count " + std::to_string(M) + " outside 1.." +
                                                           std::to_string(d.max_rows));
    if (w.q.out != 2u * d.Hq * d.Dh || w.k.out != d.Hkv * d.Dh || w.v.out != d.Hkv * d.Dh || w.o.out != d.D)
        throw std::runtime_error("qwen4: attention weights do not match the configured shapes");
    if (h != nil && M != 1u) throw std::runtime_error("qwen4: encode_attn fuses the inject only for one row");
    id qp = I.qkv, kp = I.q, vp = I.k;   // aliases, see Impl and encode_attn_core
    encode_linear(enc, w.q, x, 0, qp, 0, M);
    encode_linear(enc, w.k, x, 0, kp, 0, M);
    encode_linear(enc, w.v, x, 0, vp, 0, M);
    encode_attn_core(enc, w, c, x, M, pos, /*proj_barrier=*/true);
    encode_out(enc, w.o, I.gn, y, M, h, inject);
}

// proj_barrier: the caller recorded the q/k/v projections without a barrier after them (this records the indexer projection
// next to them, then the barrier); else it put a barrier after them (the indexer projection gets its own).
void Branches::encode_attn_core(id<MTLComputeCommandEncoder> enc, const AttnWeights& w, const KvCache& c, id x, uint32_t M, uint32_t pos,
                                bool proj_barrier) {
    Impl& I = *impl_;
    const BranchDims& d = I.d;
    if (M == 0 || M > d.max_rows) throw std::runtime_error("qwen4: encode_attn row count " + std::to_string(M) + " outside 1.." +
                                                           std::to_string(d.max_rows));
    if (uint64_t(pos) + M > c.cap)
        throw std::runtime_error("qwen4: attention at positions " + std::to_string(pos) + ".." + std::to_string(pos + M - 1) +
                                 " is past the KV cache capacity of " + std::to_string(c.cap) + " tokens");
    id qp = I.qkv, kp = I.q, vp = I.k, aq = I.yg, gate = I.z, ao = I.gn;   // aliases, see Impl
    const uint32_t kv_len = pos + M;
    // QSA: the full index_qk_proj when this chunk selects, else only its key rows (the block keys are kept from the start).
    const bool qsa = I.has_qsa && w.idx.proj.out != 0, sparse = qsa && I.qsa.sparse(pos, M);
    if (qsa) encode_linear(enc, sparse ? w.idx.proj : w.idx.proj_k, x, 0, I.qsa.proj(), 0, M);
    if (proj_barrier || qsa) barrier(enc);

    const FullAttnParams fp{M,          d.Hq, d.Hkv, d.Dh, d.rotary_dim, pos, kv_len, d.rope_theta, d.eps,
                            1.0f / std::sqrt(float(d.Dh)), 1u, 0, 0u, 0u};
    // q_norm, RoPE on the first rotary_dim dims (NeoX pairs), gate split out: Q and gate float32 [M, Hq, Dh].
    [enc setComputePipelineState:(id<MTLComputePipelineState>)I.q_prep];
    bind_buffers(enc, {qp, w.q_norm, aq, gate});
    [enc setBytes:&fp length:sizeof(fp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(d.Hq, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    // k_norm and RoPE, then K and V as half into cache rows pos..pos+M-1.
    [enc setComputePipelineState:(id<MTLComputePipelineState>)I.kv_prep];
    bind_buffers(enc, {kp, vp, w.k_norm});
    [enc setBytes:&fp length:sizeof(fp) atIndex:3];
    bind_buffers(enc, {c.k, c.v}, 4);
    [enc dispatchThreadgroups:MTLSizeMake(d.Hkv, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    if (qsa) I.qsa.encode_prep(enc, w.idx, c.idx, M, pos, sparse);
    barrier(enc);
    if (sparse) {
        encode_attn_sparse(enc, c, M, pos);
        return;
    }

    // Causal attention over kv_len keys, out * sigmoid(gate) as half [M, Hq Dh], at every row count with the 24-row pass:
    // its scores and P V accumulate in FP32. The 8-row and 48-row passes accumulate the 64-dim partial scores (and the
    // 48-row one P V) in FP16, which on layer 3 of p_chat gave 4.5x the error against the float32 reference (relative
    // L2 1.7e-3 against 3.7e-4) at the same speed.
    const uint32_t BQ = 24u;
    if (M <= kDecodeRows) {
        // One pass per row, each exactly the M = 1 pass at position pos + r (its own KV length and split count, its own
        // slice of the split partials), so a row's output does not depend on M. The passes and then the combines run
        // concurrently.
        const uint32_t slots_per_row = d.Hq * 128u;   // choose_splits caps the split count at 128
        if (size_t(M) * slots_per_row > kMaxSplitSlots) throw std::runtime_error("qwen4: attention split scratch too small");
        const size_t q_bytes = size_t(d.Hq) * d.Dh * 4u, o_bytes = size_t(d.Hq) * d.Dh * 2u;
        uint32_t row_splits[kDecodeRows];
        UnifiedAttnParams rp[kDecodeRows];
        for (uint32_t r = 0; r < M; ++r) {
            const uint32_t p = pos + r, len = p + 1u;
            row_splits[r] = choose_splits(len, 1u, d.Hq, d.Hkv, d.Dh, I.gpu_cores, I.bw_gbs, kMaxSplitSlots, BQ);
            UnifiedAttnParams& u = rp[r];
            u = UnifiedAttnParams{};
            u.Q_batch = 1u;
            u.kv_len = len;
            u.q_start_pos = p;
            u.num_splits = row_splits[r];
            u.scale_log2 = (1.0f / std::sqrt(float(d.Dh))) * 1.4426950408889634f;
            u.mask_mode = 0u;
            u.mask_base_pos = p;
            u.min_q_pos = p;
            u.max_q_pos = p;
            u.use_page_table = 0u;
            u.num_q_heads = d.Hq;
            u.num_kv_heads = d.Hkv;
            u.head_dim = d.Dh;
            u.flags = UATTN_FLAG_HAS_GATE | UATTN_FLAG_OUT_F16;
            const size_t so = size_t(r) * slots_per_row;
            const bool split = row_splits[r] > 1u;
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.attn_2d];
            bind_buffers(enc, {{aq, r * q_bytes}, c.k, c.v, I.dummy, I.dummy, {gate, r * q_bytes}, split ? BufferBinding{I.split_o, so * d.Dh * 2u} : BufferBinding{ao, r * o_bytes},
                               split ? BufferBinding{I.split_lse, so * 4u} : BufferBinding{I.dummy, 0}});
            [enc setBytes:&u length:sizeof(u) atIndex:8];
            [enc setBuffer:(id<MTLBuffer>)I.dummy offset:0 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(d.Hq / d.Hkv, BQ), d.Hkv, row_splits[r]) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
        }
        bool any_split = false;
        for (uint32_t r = 0; r < M; ++r) any_split = any_split || row_splits[r] > 1u;
        if (any_split) {
            barrier(enc);
            for (uint32_t r = 0; r < M; ++r) {
                if (row_splits[r] == 1u) continue;
                const size_t so = size_t(r) * slots_per_row;
                [enc setComputePipelineState:(id<MTLComputePipelineState>)I.combine];
                bind_buffers(enc, {{I.split_o, so * d.Dh * 2u}, {I.split_lse, so * 4u}, {gate, r * q_bytes}, {ao, r * o_bytes}});
                [enc setBytes:&rp[r] length:sizeof(rp[r]) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(d.Hq, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        }
        barrier(enc);
        return;
    }
    const uint32_t q_rows = M * (d.Hq / d.Hkv);
    const uint32_t splits = choose_splits(kv_len, M, d.Hq, d.Hkv, d.Dh, I.gpu_cores, I.bw_gbs, kMaxSplitSlots, BQ);
    UnifiedAttnParams up{};
    up.Q_batch = M;
    up.kv_len = kv_len;
    up.q_start_pos = pos;
    up.num_splits = splits;
    up.scale_log2 = (1.0f / std::sqrt(float(d.Dh))) * 1.4426950408889634f;
    up.mask_mode = 0u;
    up.mask_base_pos = pos;
    up.min_q_pos = pos;
    up.max_q_pos = pos + M - 1u;
    up.use_page_table = 0u;
    up.num_q_heads = d.Hq;
    up.num_kv_heads = d.Hkv;
    up.head_dim = d.Dh;
    up.flags = UATTN_FLAG_HAS_GATE | UATTN_FLAG_OUT_F16;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)I.attn_2d];
    bind_buffers(enc, {aq, c.k, c.v, I.dummy, I.dummy, gate, splits == 1u ? ao : I.split_o, splits == 1u ? I.dummy : I.split_lse});
    [enc setBytes:&up length:sizeof(up) atIndex:8];
    [enc setBuffer:(id<MTLBuffer>)I.dummy offset:0 atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(q_rows, BQ), d.Hkv, splits) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
    if (splits > 1u) {
        barrier(enc);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)I.combine];
        bind_buffers(enc, {I.split_o, I.split_lse, gate, ao});
        [enc setBytes:&up length:sizeof(up) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(d.Hq, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    barrier(enc);
}

id Branches::proj_buf(bool attn, int i) const {
    const Impl& I = *impl_;
    if (attn) return i == 0 ? I.qkv : (i == 1 ? I.q : I.k);
    return i == 0 ? I.qkv : I.z;
}

id Branches::core_out() const { return impl_->gn; }

void Branches::encode_transpose(id<MTLComputeCommandEncoder> enc, bool to_float, id src, size_t src_off, uint32_t ss, id dst,
                                size_t dst_off, uint32_t ds, uint32_t R, uint32_t C) {
    if (R == 0 || C == 0) return;
    const kgen::AneTransposeRt rt{R, C, ss, ds};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)(to_float ? impl_->tr_h2f : impl_->tr_h2h)];
    bind_buffers(enc, {{src, src_off}, {dst, dst_off}});
    [enc setBytes:&rt length:sizeof(rt) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(C, 32u), ceil_div(R, 32u), 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
}

void Branches::encode_attn_sparse(id<MTLComputeCommandEncoder> enc, const KvCache& c, uint32_t M, uint32_t pos) {
    Impl& I = *impl_;
    const BranchDims& d = I.d;
    id aq = I.yg, gate = I.z, ao = I.gn;   // as in encode_attn
    I.qsa.encode_select(enc, c.idx, M, pos);
    barrier(enc);
    // Each token reads at most topk + 1 blocks; one threadgroup per (token, KV head) and split.
    const QsaDims& qd = I.qsa.dims();
    const uint32_t splits = choose_splits((qd.topk + 1u) * qd.compress, M, d.Hq, d.Hkv, d.Dh, I.gpu_cores, I.bw_gbs, kMaxSplitSlots,
                                          d.Hq / d.Hkv);
    I.qsa.encode_attn(enc, aq, c.k, c.v, gate, splits == 1u ? ao : I.split_o, splits == 1u ? I.dummy : I.split_lse, M, pos, splits);
    if (splits > 1u) {
        barrier(enc);
        UnifiedAttnParams up{};
        up.Q_batch = M;
        up.num_splits = splits;
        up.num_q_heads = d.Hq;
        up.num_kv_heads = d.Hkv;
        up.head_dim = d.Dh;
        [enc setComputePipelineState:(id<MTLComputePipelineState>)I.combine];
        bind_buffers(enc, {I.split_o, I.split_lse, gate, ao});
        [enc setBytes:&up length:sizeof(up) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(d.Hq, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    barrier(enc);
}

void Branches::encode_head_argmax(id<MTLComputeCommandEncoder> enc, const Q4W& head, id x, size_t x_off, id logits,
                                  id argmax_out, size_t logits_off, size_t argmax_off) {
    const Impl& I = *impl_;
    if (I.head_max == nil || head.out != I.head_n || head.in != I.head_k)
        throw std::runtime_error("qwen4: the LM head kernels were not generated for this weight");
    const uint32_t n_tg = ceil_div(head.out, 8u);
    const QmmParams qp{1u, head.out, head.in, 0u};   // add_residual 0: the logits are written
    [enc setComputePipelineState:(id<MTLComputePipelineState>)I.head_max];
    bind_buffers(enc, {head.w, head.s, head.b, {x, x_off}, {logits, logits_off}, I.parts});
    [enc setBytes:&qp length:sizeof(qp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    barrier(enc);
    [enc setComputePipelineState:(id<MTLComputePipelineState>)I.argmax2];
    bind_buffers(enc, {I.parts, {argmax_out, argmax_off}});
    [enc setBytes:&n_tg length:sizeof(n_tg) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Branches::encode_copy_f32(id<MTLComputeCommandEncoder> enc, id src, size_t src_off, id dst, size_t dst_off, uint32_t n) {
    [enc setComputePipelineState:(id<MTLComputePipelineState>)impl_->copy];
    bind_buffers(enc, {{src, src_off}, {dst, dst_off}});
    [enc setBytes:&n length:sizeof(n) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

}  // namespace q4m

// ------------------------------------------------------------------------------------------------ model
namespace mi {

struct Qwen4Model::Impl {
    explicit Impl(MetalContext& c) : ctx(c) {}
    MetalContext& ctx;
    ModelInfo info;
    q4m::Dims dims;
    q4m::BranchDims bd;
    int ctx_limit = 2048;
    size_t gdn_state_bytes = 0;
    struct Layer {
        bool attn = false;
        int state = -1;   // index into gdn or kv
        int ple = -1;     // index into ples
        q4m::HcWeights attn_hc, mlp_hc;
        q4m::MoeWeights moe;
        q4m::GdnWeights gdn;
        q4m::AttnWeights at;
    };
    std::vector<Layer> layers;
    q4m::HcWeights final_hc;
    q4m::Q4W lm_head;
    SafetensorsStore store;
    CpuMmapQ4Weight embed;
    q4m::HyperConn hc;
    q4m::Moe moe;
    std::vector<std::unique_ptr<q4m::Ple>> ples;
    q4m::Branches br;
    std::vector<q4m::GdnState> gdn;
    std::vector<q4m::KvCache> kv;
    id e = nil, h = nil, x = nil, y = nil, inject = nil, h_last = nil, logits = nil, argmax = nil;
    int pos = 0;

    // ANE prefill (Qwen4AneConfig): the packs, and the activations of the second chunk in flight (the first uses e, h, x, y,
    // inject above).
    std::unique_ptr<q4m::AneProj> ane;
    int ane_min = 640;
    id e1 = nil, h1 = nil, x1 = nil, y1 = nil, inject1 = nil;

    // Debug dump (MOMETAL_QWEN4_DUMP, see forward()). Buffers are allocated on first use.
    struct Dump {
        std::string dir;          // empty: off
        int seq = 0;              // forward calls dumped since the last reset()
        uint32_t keep = 64;       // logits rows written: the last `keep` positions of the call
        std::vector<int> slot;    // per layer: its index among the dumped layers, or -1 (MOMETAL_QWEN4_DUMP_LAYERS)
        int n_slots = 0;
        uint32_t call_n = 0;      // tokens of the current forward call
        uint32_t call_done = 0;   // of which earlier chunks covered this many
        id logits = nil, argmax = nil, act = nil;
        size_t act_bytes = 0;
        uint32_t logit_rows = 0;  // rows of `logits`: the kept rows of a chunk, then one row for the others
        // First row of the current chunk (of M rows) whose logits are written: the last `keep` positions of the call.
        uint32_t first_kept(uint32_t M) const {
            const uint32_t keep_from = call_n > keep ? call_n - keep : 0u;
            return keep_from > call_done ? std::min(M, keep_from - call_done) : 0u;
        }
        // Activations dumped per layer: h after the layer, the branch input and output, the MoE input and output.
        static constexpr int kKinds = 5;
        static constexpr const char* kSuffix[kKinds] = {".f32", "_br_in.f16", "_br_out.f32", "_moe_in.f16", "_moe_out.f32"};
        size_t row_bytes(int kind, const q4m::Dims& d) const {
            const size_t D = d.D;
            return kind == 0 ? size_t(d.HC) * D * 4u : (kind == 1 || kind == 3) ? D * 2u : D * 4u;
        }
        size_t offset(int s, int kind, uint32_t M, const q4m::Dims& d) const {   // [slot][kind][M rows]
            size_t off = 0;
            for (int k = 0; k < kKinds; ++k) off += row_bytes(k, d) * M;
            off *= size_t(s);
            for (int k = 0; k < kind; ++k) off += row_bytes(k, d) * M;
            return off;
        }
    } dump;

    // Stage profile (MOMETAL_QWEN4_PROFILE, see run_chunk()).
    enum { kProfTile = 0, kProfPle, kProfMix, kProfGdn, kProfAttn, kProfInject, kProfMoe, kProfHead, kProfCount };
    bool prof_on = false;
    double prof_ms[kProfCount] = {};

    void run_chunk(const int* tokens, uint32_t M, bool last, double* gpu_ms);
    void ensure_capacity(uint32_t tokens);
    // Two chunks of MA and MB tokens with the input projections on the ANE (see run_pair's comment).
    void run_pair(const int* tokens, uint32_t MA, uint32_t MB, bool last, double* gpu_ms);
    void dump_files(const int* tokens, uint32_t M);
    void dump_alloc(uint32_t rows);
};

namespace {

int64_t cfg_int(const Json& tc, const char* key, int64_t def) { return tc.contains(key) ? tc[key].as_int(def) : def; }
inline uint32_t ceil_div_u(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

}  // namespace

Qwen4Model::Qwen4Model(MetalContext& ctx, const std::string& model_dir, int max_seq_len, const Qwen4AneConfig& ane_cfg)
    : impl_(std::make_unique<Impl>(ctx)) {
    Impl& I = *impl_;
    const auto t0 = std::chrono::steady_clock::now();
    id<MTLDevice> dev = (id<MTLDevice>)ctx.device();

    // ---- config.json
    const Json cfg = parse_json(read_file_to_string(model_dir + "/config.json"));
    const Json& tc = cfg.contains("text_config") ? cfg["text_config"] : cfg;
    q4m::Dims& dm = I.dims;
    dm.D = static_cast<uint32_t>(cfg_int(tc, "hidden_size", 2048));
    dm.HC = static_cast<uint32_t>(cfg_int(tc, "hc_count", 4));
    dm.R = static_cast<uint32_t>(cfg_int(tc, "hc_lowrank", 256));
    dm.E = static_cast<uint32_t>(cfg_int(tc, "num_experts", 256));
    dm.K = static_cast<uint32_t>(cfg_int(tc, "num_experts_per_tok", 8));
    dm.I = static_cast<uint32_t>(cfg_int(tc, "moe_intermediate_size", 512));
    dm.SI = static_cast<uint32_t>(cfg_int(tc, "shared_expert_intermediate_size", 512));
    dm.eps = static_cast<float>(tc["rms_norm_eps"].as_double(1e-6));
    dm.max_rows = 2048;   // prefill chunk: 2048 rows give the MoE about 64 rows per routed expert
    q4m::BranchDims& bd = I.bd;
    bd.D = dm.D;
    bd.Hk = static_cast<uint32_t>(cfg_int(tc, "linear_num_key_heads", 16));
    bd.Hv = static_cast<uint32_t>(cfg_int(tc, "linear_num_value_heads", 32));
    bd.Dk = static_cast<uint32_t>(cfg_int(tc, "linear_key_head_dim", 128));
    bd.Dv = static_cast<uint32_t>(cfg_int(tc, "linear_value_head_dim", 128));
    bd.conv_kernel = static_cast<uint32_t>(cfg_int(tc, "linear_conv_kernel_dim", 4));
    bd.Hq = static_cast<uint32_t>(cfg_int(tc, "num_attention_heads", 16));
    bd.Hkv = static_cast<uint32_t>(cfg_int(tc, "num_key_value_heads", 2));
    bd.Dh = static_cast<uint32_t>(cfg_int(tc, "head_dim", 256));
    double rope_theta = 1e7, partial_rot = tc["partial_rotary_factor"].as_double(0.25);
    if (tc["rope_parameters"].is_object()) {
        const Json& rp = tc["rope_parameters"];
        rope_theta = rp["rope_theta"].as_double(rope_theta);
        partial_rot = rp["partial_rotary_factor"].as_double(partial_rot);
    } else {
        rope_theta = tc["rope_theta"].as_double(rope_theta);
    }
    bd.rope_theta = static_cast<float>(rope_theta);
    bd.rotary_dim = static_cast<uint32_t>(std::lround(double(bd.Dh) * partial_rot));
    bd.eps = dm.eps;
    const std::string gate_type = tc["output_gate_type"].is_string() ? tc["output_gate_type"].as_string()
                                                                     : (tc["hidden_act"].is_string() ? tc["hidden_act"].as_string() : "silu");
    if (gate_type != "sigmoid" && gate_type != "silu") throw std::runtime_error("qwen4: unsupported output_gate_type " + gate_type);
    bd.gate_sigmoid = (gate_type == "sigmoid");
    bd.max_rows = dm.max_rows;
    bd.hc = dm.HC;
    // QSA indexer (one key head: indexer_kv_heads 1). The KV caches start at 4096 tokens and grow (ensure_capacity).
    q4m::QsaDims& qd = bd.qsa_dims;
    qd.IH = static_cast<uint32_t>(cfg_int(tc, "indexer_n_heads", 4));
    qd.ID = static_cast<uint32_t>(cfg_int(tc, "indexer_head_dim", 128));
    qd.compress = static_cast<uint32_t>(cfg_int(tc, "indexer_compress_ratio", 4));
    if (qd.compress == 0 || cfg_int(tc, "indexer_kv_heads", 1) != 1) throw std::runtime_error("qwen4: the QSA indexer needs indexer_kv_heads 1");
    qd.topk = static_cast<uint32_t>(cfg_int(tc, "indexer_budget", 2048) / qd.compress);
    const int64_t max_pos = cfg_int(tc, "max_position_embeddings", 1048576);
    I.ctx_limit = static_cast<int>(std::min<int64_t>(max_seq_len > 0 ? max_seq_len : kDefaultMaxContext, max_pos));
    if (I.ctx_limit <= 0) throw std::runtime_error("qwen4: the context limit must be positive");
    bd.kv_capacity = static_cast<uint32_t>(std::min(I.ctx_limit, 4096));
    if (tc["tie_word_embeddings"].as_bool(false)) throw std::runtime_error("qwen4: tied word embeddings are not supported");

    const int n_layers = static_cast<int>(cfg_int(tc, "num_hidden_layers", 40));
    const int vocab = static_cast<int>(cfg_int(tc, "vocab_size", 248320));
    std::vector<bool> is_attn(static_cast<size_t>(n_layers), false);
    const Json::Array& lt = tc["layer_types"].as_array();
    if (!lt.empty()) {
        if (static_cast<int>(lt.size()) != n_layers) throw std::runtime_error("qwen4: layer_types has the wrong length");
        for (int i = 0; i < n_layers; ++i) {
            const std::string& t = lt[static_cast<size_t>(i)].as_string();
            if (t == "full_attention" || t == "indexed_attention") is_attn[static_cast<size_t>(i)] = true;
            else if (t != "linear_attention") throw std::runtime_error("qwen4: unknown layer type " + t);
        }
    } else {
        const int k = static_cast<int>(cfg_int(tc, "full_attention_interval", 4));
        for (int i = 0; i < n_layers; ++i) is_attn[static_cast<size_t>(i)] = ((i + 1) % k == 0);
    }
    std::vector<int> ple_layers;   // 0-based
    for (const Json& v : tc["ple_layer_ids"].as_array()) ple_layers.push_back(static_cast<int>(v.as_int(0)) - 1);
    int32_t text_eos = 248044;
    if (tc["eos_token_id"].is_array() && !tc["eos_token_id"].as_array().empty()) text_eos = static_cast<int32_t>(tc["eos_token_id"][0].as_int(text_eos));
    else if (tc["eos_token_id"].is_number()) text_eos = static_cast<int32_t>(tc["eos_token_id"].as_int(text_eos));

    // ---- weights
    std::vector<std::string> skip = {"model.vision_tower.", "model.visual.", "vision_tower.", "visual.", "mtp.", "model.mtp.",
                                     "model.embed_tokens."};
    for (int l : ple_layers) skip.push_back("model.layers." + std::to_string(l) + ".ple.ple_embedding.ngram_embedding.");
    I.store.load_dir(ctx.device(), model_dir, skip, /*prefetch_now=*/true, /*allow_unaligned_q4=*/true);
    if (!I.embed.open(model_dir, "model.embed_tokens")) throw std::runtime_error("qwen4: model.embed_tokens not found in " + model_dir);
    if (I.embed.in_dim() != dm.D || static_cast<int>(I.embed.out_dim()) != vocab)
        throw std::runtime_error("qwen4: embed_tokens is " + std::to_string(I.embed.out_dim()) + " x " + std::to_string(I.embed.in_dim()) +
                                 ", config.json implies " + std::to_string(vocab) + " x " + std::to_string(dm.D));
    I.lm_head = q4m::load_q4w(I.store, "lm_head");
    if (I.lm_head.out != static_cast<uint32_t>(vocab) || I.lm_head.in != dm.D) throw std::runtime_error("qwen4: lm_head shape mismatch");
    I.final_hc = q4m::load_hc(I.store, "model.hyper_connection_mixer");
    I.layers.resize(static_cast<size_t>(n_layers));
    int n_gdn = 0, n_attn = 0;
    std::vector<const q4m::Q4W*> linears;
    for (int i = 0; i < n_layers; ++i) {
        Impl::Layer& L = I.layers[static_cast<size_t>(i)];
        const std::string p = "model.layers." + std::to_string(i);
        L.attn = is_attn[static_cast<size_t>(i)];
        L.attn_hc = q4m::load_hc(I.store, p + ".attn_hyper_connection");
        L.mlp_hc = q4m::load_hc(I.store, p + ".mlp_hyper_connection");
        L.moe = q4m::load_moe(I.store, p + ".mlp");
        if (L.attn) {
            L.at = q4m::load_attn(I.store, p + ".self_attn");
            L.at.idx = q4m::load_qsa(I.store, p + ".self_attn.indexer", bd.qsa_dims);
            L.state = n_attn++;
            for (const q4m::Q4W* w : {&L.at.q, &L.at.k, &L.at.v, &L.at.o, &L.at.idx.proj, &L.at.idx.proj_k}) linears.push_back(w);
        } else {
            L.gdn = q4m::load_gdn(I.store, p + ".linear_attn");
            L.state = n_gdn++;
            for (const q4m::Q4W* w : {&L.gdn.qkv, &L.gdn.z, &L.gdn.out}) linears.push_back(w);
        }
    }

    // ---- parts and kernels
    I.hc.init(dev, dm);
    I.moe.init(dev, dm);
    for (size_t j = 0; j < ple_layers.size(); ++j) {
        const int l = ple_layers[j];
        if (l < 0 || l >= n_layers) throw std::runtime_error("qwen4: ple_layer_ids out of range");
        q4m::PleConfig pc;
        pc.layer = static_cast<uint32_t>(l);
        pc.ple_index = static_cast<uint32_t>(j);
        pc.ngram_size = static_cast<uint32_t>(cfg_int(tc, "ngram_size", pc.ngram_size));
        pc.heads_per_ngram = static_cast<uint32_t>(cfg_int(tc, "heads_per_ngram", pc.heads_per_ngram));
        pc.ngram_vocab_size_base = static_cast<uint64_t>(cfg_int(tc, "ngram_vocab_size_base", static_cast<int64_t>(pc.ngram_vocab_size_base)));
        pc.ple_embed_dim = static_cast<uint32_t>(cfg_int(tc, "ple_embed_dim", pc.ple_embed_dim));
        pc.conv_kernel = static_cast<uint32_t>(cfg_int(tc, "ple_conv_kernel_size", pc.conv_kernel));
        pc.seed = static_cast<uint64_t>(cfg_int(tc, "seed", static_cast<int64_t>(pc.seed)));
        pc.vocab_size = static_cast<uint32_t>(vocab);
        pc.eos_token_id = text_eos;
        auto ple = std::make_unique<q4m::Ple>();
        ple->init(dev, model_dir, I.store, pc, dm);
        I.layers[static_cast<size_t>(l)].ple = static_cast<int>(I.ples.size());
        I.ples.push_back(std::move(ple));
    }
    I.br.init(dev, bd, linears, &I.lm_head, ctx.estimated_gpu_cores(), ctx.estimated_bandwidth_gbs());
    for (int j = 0; j < n_gdn; ++j) I.gdn.push_back(I.br.new_gdn_state());
    for (int j = 0; j < n_attn; ++j) I.kv.push_back(I.br.new_kv_cache());

    // ---- activations
    auto buf = [&](size_t bytes, bool shared) {
        id b = [dev newBufferWithLength:std::max<size_t>(bytes, 16)
                                options:(shared ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate)];
        if (b == nil) throw std::runtime_error("qwen4: buffer allocation failed");
        return b;
    };
    const size_t R = dm.max_rows;
    I.e = buf(R * dm.D * 4, true);
    I.h = buf(R * dm.HC * dm.D * 4, false);
    I.x = buf(R * dm.D * 2, false);
    I.y = buf(R * dm.D * 4, false);
    I.inject = buf(R * dm.HC * 4, false);
    I.h_last = buf(size_t(dm.HC) * dm.D * 4, false);
    I.logits = buf(size_t(vocab) * 4, true);
    I.argmax = buf(16, true);

    // ---- ANE prefill
    if (!ane_cfg.dir.empty()) {
        try {
            const uint32_t ch[q4m::AneProj::PLANES] = {dm.D, bd.C() + bd.Hv * bd.Dv, 2u * bd.Hq * bd.Dh + 2u * bd.Hkv * bd.Dh};
            std::vector<bool> attn;
            for (const auto& L : I.layers) attn.push_back(L.attn);
            std::string fmt = ane_cfg.format;
            for (const char* f : {"f16", "i8"}) {
                NSString* p = [NSString stringWithUTF8String:(ane_cfg.dir + "/L0_in_" + f + ".mlmodelc").c_str()];
                if (fmt.empty() && [[NSFileManager defaultManager] fileExistsAtPath:p]) fmt = f;
            }
            if (fmt.empty()) throw std::runtime_error("no L0_in_<format>.mlmodelc in " + ane_cfg.dir);
            I.ane = std::make_unique<q4m::AneProj>(dev, ane_cfg.dir, fmt, attn, ch, static_cast<int>(dm.max_rows));
            I.ane_min = std::max(2, ane_cfg.min_tokens);
            I.e1 = buf(R * dm.D * 4, true);
            I.h1 = buf(R * dm.HC * dm.D * 4, false);
            I.x1 = buf(R * dm.D * 2, false);
            I.y1 = buf(R * dm.D * 4, false);
            I.inject1 = buf(R * dm.HC * 4, false);
            std::fprintf(stderr, "[qwen4] ANE prefill: %zu input-projection packs (%s, %d rows per dispatch) from %s, loaded in %.0f ms\n",
                         I.layers.size(), fmt.c_str(), I.ane->rows(), ane_cfg.dir.c_str(), I.ane->load_ms());
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[qwen4] ANE prefill unavailable (%s); running on the GPU only\n", e.what());
            I.ane.reset();
        }
    }
    reset();

    // ---- info
    ModelInfo& info = I.info;
    info.arch = "qwen4";
    info.model_dir = model_dir;
    info.quant_desc = "4-bit affine g64 (mlx), f16 KV";
    info.vocab_size = vocab;
    info.hidden_size = static_cast<int>(dm.D);
    info.num_layers = n_layers;
    info.max_seq_len = I.ctx_limit;
    if (cfg["eos_token_id"].is_array()) {
        for (const Json& v : cfg["eos_token_id"].as_array()) info.eos_token_ids.push_back(static_cast<int>(v.as_int(0)));
    } else if (cfg["eos_token_id"].is_number()) {
        info.eos_token_ids.push_back(static_cast<int>(cfg["eos_token_id"].as_int(0)));
    }
    if (std::find(info.eos_token_ids.begin(), info.eos_token_ids.end(), text_eos) == info.eos_token_ids.end())
        info.eos_token_ids.push_back(text_eos);
    info.mapped_weight_bytes = I.store.total_mapped_bytes();
    I.gdn_state_bytes = size_t(n_gdn) * (size_t(bd.conv_kernel - 1) * bd.C() + size_t(bd.Hv) * bd.Dv * bd.Dk) * 4u;
    info.kv_cache_bytes = size_t(n_attn) * q4m::Branches::kv_bytes(bd, bd.kv_capacity) + I.gdn_state_bytes;
    info.load_time_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

Qwen4Model::~Qwen4Model() = default;

const ModelInfo& Qwen4Model::info() const { return impl_->info; }
int Qwen4Model::position() const { return impl_->pos; }

void Qwen4Model::reset() {
    Impl& I = *impl_;
    for (const q4m::GdnState& s : I.gdn) q4m::Branches::zero(s);
    for (auto& p : I.ples) p->reset();
    I.pos = 0;
    I.dump.seq = 0;
}

void Qwen4Model::Impl::run_chunk(const int* tokens, uint32_t M, bool last, double* gpu_ms) {
    const uint32_t D = dims.D, HC = dims.HC;
    const bool dumping = !dump.dir.empty();
    const size_t V = static_cast<size_t>(info.vocab_size), row_bytes = size_t(HC) * D * 4u;
    if (dumping) dump_alloc(M);
    embed.gather_f32(tokens, static_cast<int>(M), static_cast<float*>([(id<MTLBuffer>)e contents]));
    // Decode and speculative verify (M <= kDecodeRows): the MoE (and for one row the branch too) adds its output into h
    // itself (the inject is the epilogue of its last dispatch). Outside the debug dump and the profile, the work goes out
    // in several command buffers, committed as soon as each is encoded so the GPU starts while the CPU encodes the rest;
    // the n-gram gather of a PLE layer runs after the layers before it are committed; and the CPU polls for the end
    // instead of sleeping (the wake-up after waitUntilCompleted cost ~0.5 ms per token). The model's buffers outlive every
    // command buffer, so they need no retain.
    // A prefill chunk (M > kDecodeRows) also goes out in several command buffers (one every 2 layers), with the n-gram
    // rows of the PLE layers prepared just before the first of them, and each MoE output added into h by the next
    // layer's mix (encode_inject_mix).
    const bool small = M <= q4m::Branches::kDecodeRows;
    const bool profiling = prof_on;
    const bool dsplit = small && !dumping && !profiling, psplit = !small;
    if (!dsplit && !psplit)
        for (auto& p : ples) p->prepare(tokens, M);
    bool ple_ready = !psplit || ples.empty();
    auto new_cb = [&]() {
        return (id<MTLCommandBuffer>)(dsplit ? ctx.new_unretained_command_buffer() : ctx.new_command_buffer());
    };
    id<MTLCommandBuffer> cb = new_cb();
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    std::vector<id<MTLCommandBuffer>> committed;   // earlier command buffers of this chunk, in commit order
    auto flush = [&]() {   // commit what is encoded and continue in a new command buffer
        [enc endEncoding];
        [cb commit];
        committed.push_back(cb);
        cb = new_cb();
        enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    };
    // MOMETAL_QWEN4_PROFILE (debug): each stage in its own command buffer; cut(k) adds the GPU time since the last cut to
    // prof_ms[k] (printed by forward()).
    auto cut = [&](int k) {
        if (!profiling) return;
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        MetalContext::check_command_buffer(cb, "qwen4 forward (profile)");
        const double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        prof_ms[k] += ms;
        if (gpu_ms != nullptr) *gpu_ms += ms;
        cb = new_cb();
        enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    };
    // Copies activation `kind` of layer li (M rows, as 32-bit words) into the dump buffer, then a barrier.
    auto dump_act = [&](size_t li, int kind, id src) {
        const int s = dumping ? dump.slot[li] : -1;
        if (s < 0) return;
        br.encode_copy_f32(enc, src, 0, dump.act, dump.offset(s, kind, M, dims),
                           static_cast<uint32_t>(dump.row_bytes(kind, dims) * M / 4u));
        q4m::barrier(enc);
    };
    hc.encode_tile(enc, e, h, M);
    q4m::barrier(enc);
    cut(kProfTile);
    size_t li = 0;
    bool inject_pending = false;   // the last MoE output (y) is not yet in h
    for (const Layer& L : layers) {
        if (psplit && !profiling && (li == 1u || (li > 1u && li % 2u == 0u))) flush();
        if (L.ple >= 0 && !ple_ready) {
            for (auto& p : ples) p->prepare(tokens, M);
            ple_ready = true;
        }
        if (L.ple >= 0) {   // h += ple(h)
            if (dsplit) {
                flush();
                ples[static_cast<size_t>(L.ple)]->prepare(tokens, M);
            }
            if (inject_pending) {
                hc.encode_inject(enc, h, y, inject, M);
                q4m::barrier(enc);
                inject_pending = false;
            }
            ples[static_cast<size_t>(L.ple)]->encode(enc, h, M);
            q4m::barrier(enc);
            cut(kProfPle);
        }
        if (inject_pending) hc.encode_inject_mix(enc, L.attn_hc, h, y, x, inject, M);
        else                hc.encode_mix(enc, L.attn_hc, h, x, inject, M);
        inject_pending = false;
        q4m::barrier(enc);
        cut(kProfMix);
        dump_act(li, 1, x);
        const bool one = M == 1u;
        if (L.attn)
            br.encode_attn(enc, L.at, kv[static_cast<size_t>(L.state)], x, y, M, static_cast<uint32_t>(pos), one ? h : nil,
                           one ? inject : nil);
        else
            br.encode_gdn(enc, L.gdn, gdn[static_cast<size_t>(L.state)], x, y, M, one ? h : nil, one ? inject : nil);
        q4m::barrier(enc);
        cut(L.attn ? kProfAttn : kProfGdn);
        dump_act(li, 2, y);
        if (psplit) {   // prefill: the inject goes into the mix's norm pass
            hc.encode_inject_mix(enc, L.mlp_hc, h, y, x, inject, M);
        } else {
            if (!one) {   // one row: the branch's output projection added it
                hc.encode_inject(enc, h, y, inject, M);
                q4m::barrier(enc);
                cut(kProfInject);
            }
            hc.encode_mix(enc, L.mlp_hc, h, x, inject, M);
        }
        q4m::barrier(enc);
        cut(kProfMix);
        dump_act(li, 3, x);
        if (small && moe.encode_inject(enc, L.moe, x, y, h, inject, M)) {   // the MoE adds its output into h
            q4m::barrier(enc);
            cut(kProfMoe);
            dump_act(li, 4, y);
        } else {
            moe.encode(enc, L.moe, x, y, M);
            q4m::barrier(enc);
            cut(kProfMoe);
            dump_act(li, 4, y);
            if (psplit && (!dumping || dump.slot[li] < 0)) {   // prefill: left to the next layer's mix (or after the loop)
                inject_pending = true;
            } else {
                hc.encode_inject(enc, h, y, inject, M);
                q4m::barrier(enc);
                cut(kProfInject);
            }
        }
        dump_act(li, 0, h);
        ++li;
        if (dsplit && (li == 4 || li == 10 || li == 20)) flush();
    }
    if (inject_pending) {
        hc.encode_inject(enc, h, y, inject, M);
        q4m::barrier(enc);
    }
    if (dumping) {   // logits and argmax of every row, each through the same path as the last row below
        const uint32_t r0 = dump.first_kept(M);
        for (uint32_t r = 0; r < M; ++r) {
            const size_t lrow = r >= r0 ? r - r0 : dump.logit_rows - 1u;   // kept rows in order; the others share the last row
            br.encode_copy_f32(enc, h, size_t(r) * row_bytes, h_last, 0, HC * D);
            q4m::barrier(enc);
            hc.encode_final(enc, final_hc, h_last, x, 1u);
            q4m::barrier(enc);
            br.encode_head_argmax(enc, lm_head, x, 0, dump.logits, dump.argmax, lrow * V * 4u, size_t(r) * 4u);
            q4m::barrier(enc);
        }
    }
    if (last) {   // the final mixer on the last row, then the LM head (no final norm)
        id hl = h;
        if (M > 1u) {
            br.encode_copy_f32(enc, h, size_t(M - 1u) * HC * D * 4u, h_last, 0, HC * D);
            q4m::barrier(enc);
            hl = h_last;
        }
        hc.encode_final(enc, final_hc, hl, x, 1u);
        q4m::barrier(enc);
        br.encode_head_argmax(enc, lm_head, x, 0, logits, argmax);
    }
    [enc endEncoding];
    [cb commit];
    if (dsplit) {
        while (cb.status < MTLCommandBufferStatusCompleted) {}
    } else {
        [cb waitUntilCompleted];
    }
    for (id<MTLCommandBuffer> c : committed) MetalContext::check_command_buffer(c, "qwen4 forward");
    MetalContext::check_command_buffer(cb, "qwen4 forward");
    if (gpu_ms != nullptr) {
        if (dsplit) {   // decode: the span from the first start to the last end
            *gpu_ms += (cb.GPUEndTime - (committed.empty() ? cb : committed.front()).GPUStartTime) * 1000.0;
        } else {        // prefill: the sum of the command buffers' GPU times
            for (id<MTLCommandBuffer> c : committed) *gpu_ms += (c.GPUEndTime - c.GPUStartTime) * 1000.0;
            *gpu_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }
    }
    if (profiling) prof_ms[kProfHead] += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    if (dumping) dump_files(tokens, M);
}

// Grows every KV cache (and its indexer state) to hold `tokens` tokens plus a quarter more (at least 4096), up to the
// context limit; the kept rows are copied on the GPU. Runs between command buffers. forward() asks for the whole call
// up front, so a fresh prompt allocates once and copies nothing, and decode grows rarely.
void Qwen4Model::Impl::ensure_capacity(uint32_t tokens) {
    if (kv.empty() || tokens <= kv.front().cap) return;
    const uint64_t want = (uint64_t(tokens) + std::max<uint64_t>(4096u, tokens / 4u) + 4095u) & ~uint64_t(4095u);
    const uint32_t cap = static_cast<uint32_t>(std::min<uint64_t>(want, static_cast<uint64_t>(ctx_limit)));
    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    for (q4m::KvCache& c : kv) br.grow_kv(c, cap, static_cast<uint32_t>(pos), blit);
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    MetalContext::check_command_buffer(cb, "qwen4 KV cache growth");
    info.kv_cache_bytes = kv.size() * q4m::Branches::kv_bytes(bd, cap) + gdn_state_bytes;
}

// Debug dump buffers for M rows: argmax (sized for two chunks when the ANE is loaded), the kept logits rows and the layer
// activations.
void Qwen4Model::Impl::dump_alloc(uint32_t M) {
    id<MTLDevice> dev = (id<MTLDevice>)ctx.device();
    auto shared = [&](size_t bytes) {
        id b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (b == nil) throw std::runtime_error("qwen4: debug dump buffer allocation of " + std::to_string(bytes) + " bytes failed");
        return b;
    };
    // argmax: every row of the call's chunk (two chunks with the ANE); logits: the kept rows, then one row for the others.
    const size_t arg_rows = size_t(dims.max_rows) * (ane ? 2u : 1u), V = static_cast<size_t>(info.vocab_size);
    if (dump.argmax == nil) dump.argmax = shared(arg_rows * 4u);
    const uint32_t rows = static_cast<uint32_t>(std::min<size_t>(dump.keep, arg_rows)) + 1u;
    if (rows > dump.logit_rows) {
        dump.logits = nil;
        dump.logits = shared(size_t(rows) * V * 4u);
        dump.logit_rows = rows;
    }
    const size_t need = dump.offset(dump.n_slots, 0, M, dims);
    if (need > dump.act_bytes) {
        dump.act = nil;
        dump.act = shared(std::max<size_t>(need, 16));
        dump.act_bytes = need;
    }
}

// Two chunks in flight, A (tokens[0, MA)) and B (tokens[MA, MA + MB)), each in its own slot of the ANE planes and its own
// activations. The ANE runs every layer's input projections; the GPU runs the rest, one command buffer per chunk and
// layer (stage G: projections in -> recurrent or attention core -> output projection -> MoE -> next layer's PLE and
// mixer -> its input projections' plane). B's stages follow A's at every layer, so its recurrent state and KV cache see
// A's tokens first, and the ANE works on one chunk while the GPU works on the other:
//   GPU  G(A)   G(B)   G'(A)   G'(B)  ...
//   ANE  in(B)  in'(A) in'(B)  in''(A)
void Qwen4Model::Impl::run_pair(const int* tokens, uint32_t MA, uint32_t MB, bool last, double* gpu_ms) {
    q4m::AneProj& A = *ane;
    const uint32_t D = dims.D, HC = dims.HC;
    const bool dumping = !dump.dir.empty();
    const size_t V = static_cast<size_t>(info.vocab_size);
    const uint32_t Mc[2] = {MA, MB};
    const int* tk[2] = {tokens, tokens + MA};
    const uint32_t pc[2] = {static_cast<uint32_t>(pos), static_cast<uint32_t>(pos) + MA};
    const uint32_t R = static_cast<uint32_t>(A.rows());
    const int nsub[2] = {static_cast<int>(ceil_div_u(MA, R)), static_cast<int>(ceil_div_u(MB, R))};
    id hs[2] = {h, h1}, xs[2] = {x, x1}, ys[2] = {y, y1}, injs[2] = {inject, inject1}, es[2] = {e, e1};
    const uint32_t VD = bd.Hv * bd.Dv, C = bd.C(), QD = bd.Hq * bd.Dh, KVD = bd.Hkv * bd.Dh;
    if (dumping) dump_alloc(MA + MB);
    for (int c = 0; c < 2; ++c) embed.gather_f32(tk[c], static_cast<int>(Mc[c]), static_cast<float*>([(id<MTLBuffer>)es[c] contents]));

    uint64_t ane_wait[2] = {0, 0};
    std::vector<id<MTLCommandBuffer>> cbs;
    // Command buffers are committed as they are encoded (cbs[0] the setup, cbs[1 + 2 l + c] chunk c's stage of layer l),
    // except that the first commit waits until the CPU work of the PLE layers (Ple::prepare, which gathers n-gram table
    // rows; layer l's runs while encoding stage l - 1) is done for both chunks, as run_chunk does it before its commit.
    size_t committed = 0, release = 0;
    for (size_t li = 0; li < layers.size(); ++li)
        if (layers[li].ple >= 0) release = std::max(release, 2 * li);
    auto commit = [&](id<MTLCommandBuffer> cb) {
        cbs.push_back(cb);
        if (cbs.size() <= release) return;
        for (; committed < cbs.size(); ++committed) [cbs[committed] commit];
    };
    // Chunk c's x (half [M, D]) -> its input plane, [channel][token] in sub-blocks of R tokens; then the ANE pack of
    // layer L runs once the command buffer gets there.
    auto to_ane = [&](id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> enc, int c, int L) {
        for (int b = 0; b < nsub[c]; ++b) {
            const uint32_t m0 = uint32_t(b) * R, rows = std::min(R, Mc[c] - m0);
            br.encode_transpose(enc, false, xs[c], size_t(m0) * D * 2u, D, A.buffer(q4m::AneProj::IN_X, c, b), 0,
                                A.stride(q4m::AneProj::IN_X), rows, D);
        }
        [enc endEncoding];
        const uint64_t g = A.next_gpu_value(c), a = A.next_ane_value(c);
        [cb encodeSignalEvent:(id<MTLSharedEvent>)A.gpu_event(c) value:g];
        A.submit(L, c, nsub[c], g, a);
        ane_wait[c] = a;
    };
    // Channels [ch0, ch0 + n) of chunk c's output plane -> float32 rows [M, n].
    auto from_plane = [&](id<MTLComputeCommandEncoder> enc, int c, q4m::AneProj::Plane p, uint32_t ch0, uint32_t n, id dst) {
        for (int b = 0; b < nsub[c]; ++b) {
            const uint32_t m0 = uint32_t(b) * R, rows = std::min(R, Mc[c] - m0);
            br.encode_transpose(enc, true, A.buffer(p, c, b), size_t(ch0) * A.stride(p) * 2u, A.stride(p), dst, size_t(m0) * n * 4u, n, n,
                                rows);
        }
    };
    auto new_enc = [&](id<MTLCommandBuffer> cb) { return [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; };
    // Layer li's PLE (if any) and attention mixer for chunk c: x = its input projections' input. pending: the previous
    // layer's MoE output (ys[c]) is not yet in h; it goes in with the mixer's norm pass (or before the PLE).
    auto mix = [&](id<MTLComputeCommandEncoder> enc, int c, size_t li, bool pending) {
        const Layer& L = layers[li];
        if (L.ple >= 0) {
            if (pending) {
                hc.encode_inject(enc, hs[c], ys[c], injs[c], Mc[c]);
                q4m::barrier(enc);
                pending = false;
            }
            ples[static_cast<size_t>(L.ple)]->prepare(tk[c], Mc[c]);
            ples[static_cast<size_t>(L.ple)]->encode(enc, hs[c], Mc[c]);
            q4m::barrier(enc);
        }
        if (pending) hc.encode_inject_mix(enc, L.attn_hc, hs[c], ys[c], xs[c], injs[c], Mc[c]);
        else         hc.encode_mix(enc, L.attn_hc, hs[c], xs[c], injs[c], Mc[c]);
        q4m::barrier(enc);
    };

    {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
        for (int c = 0; c < 2; ++c) {
            id<MTLComputeCommandEncoder> enc = new_enc(cb);
            hc.encode_tile(enc, es[c], hs[c], Mc[c]);
            q4m::barrier(enc);
            mix(enc, c, 0, false);
            to_ane(cb, enc, c, 0);
        }
        commit(cb);
    }
    for (size_t li = 0; li < layers.size(); ++li) {
        const Layer& L = layers[li];
        for (int c = 0; c < 2; ++c) {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
            [cb encodeWaitForEvent:(id<MTLSharedEvent>)A.ane_event(c) value:ane_wait[c]];
            id<MTLComputeCommandEncoder> enc = new_enc(cb);
            if (L.attn) {
                from_plane(enc, c, q4m::AneProj::OUT_ATTN, 0, 2u * QD, br.proj_buf(true, 0));
                from_plane(enc, c, q4m::AneProj::OUT_ATTN, 2u * QD, KVD, br.proj_buf(true, 1));
                from_plane(enc, c, q4m::AneProj::OUT_ATTN, 2u * QD + KVD, KVD, br.proj_buf(true, 2));
                q4m::barrier(enc);
                br.encode_attn_core(enc, L.at, kv[static_cast<size_t>(L.state)], xs[c], Mc[c], pc[c]);
            } else {
                from_plane(enc, c, q4m::AneProj::OUT_GDN, 0, C, br.proj_buf(false, 0));
                from_plane(enc, c, q4m::AneProj::OUT_GDN, C, VD, br.proj_buf(false, 1));
                q4m::barrier(enc);
                br.encode_gdn_core(enc, L.gdn, gdn[static_cast<size_t>(L.state)], xs[c], Mc[c], /*z_ready=*/true);
            }
            br.encode_linear(enc, L.attn ? L.at.o : L.gdn.out, br.core_out(), 0, ys[c], 0, Mc[c]);
            q4m::barrier(enc);
            hc.encode_inject_mix(enc, L.mlp_hc, hs[c], ys[c], xs[c], injs[c], Mc[c]);   // h += inject y, then the mixer
            q4m::barrier(enc);
            moe.encode(enc, L.moe, xs[c], ys[c], Mc[c]);
            q4m::barrier(enc);
            if (li + 1 < layers.size()) {
                mix(enc, c, li + 1, /*pending=*/true);
                to_ane(cb, enc, c, static_cast<int>(li) + 1);
            } else {
                hc.encode_inject(enc, hs[c], ys[c], injs[c], Mc[c]);
                [enc endEncoding];
            }
            commit(cb);
        }
    }
    {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = new_enc(cb);
        const size_t row_bytes = size_t(HC) * D * 4u;
        if (dumping) {   // logits and argmax of every row, as run_chunk does
            const uint32_t r0 = dump.first_kept(MA + MB);
            for (int c = 0; c < 2; ++c) {
                for (uint32_t r = 0; r < Mc[c]; ++r) {
                    const size_t o = size_t(c ? MA : 0u) + r, lrow = o >= r0 ? o - r0 : dump.logit_rows - 1u;
                    br.encode_copy_f32(enc, hs[c], size_t(r) * row_bytes, h_last, 0, HC * D);
                    q4m::barrier(enc);
                    hc.encode_final(enc, final_hc, h_last, x, 1u);
                    q4m::barrier(enc);
                    br.encode_head_argmax(enc, lm_head, x, 0, dump.logits, dump.argmax, lrow * V * 4u, o * 4u);
                    q4m::barrier(enc);
                }
            }
        }
        if (last) {
            br.encode_copy_f32(enc, h1, size_t(MB - 1u) * row_bytes, h_last, 0, HC * D);
            q4m::barrier(enc);
            hc.encode_final(enc, final_hc, h_last, x, 1u);
            q4m::barrier(enc);
            br.encode_head_argmax(enc, lm_head, x, 0, logits, argmax);
        }
        [enc endEncoding];
        commit(cb);
    }
    // Wait with a deadline: a lost ANE completion would otherwise stall the GPU queue forever.
    id<MTLCommandBuffer> tail = cbs.back();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    while (tail.status != MTLCommandBufferStatusCompleted && tail.status != MTLCommandBufferStatusError) {
        if (std::chrono::steady_clock::now() > deadline) {
            A.release_waits();
            [tail waitUntilCompleted];
            throw std::runtime_error("qwen4: ANE prefill timed out (an ANE completion never arrived)");
        }
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    for (id<MTLCommandBuffer> b : cbs) {
        [b waitUntilCompleted];
        MetalContext::check_command_buffer(b, "qwen4 ANE prefill");
    }
    // The command buffers wait on the ANE: count the span from the first start to the last end.
    if (gpu_ms != nullptr) *gpu_ms += (cbs.back().GPUEndTime - cbs.front().GPUStartTime) * 1000.0;
    if (const std::string err = A.take_error(); !err.empty()) throw std::runtime_error("qwen4: ANE prefill failed: " + err);
    if (dumping) dump_files(tokens, MA + MB);
}

// Appends this chunk's rows to the dump files of the current forward call (number dump.seq, from 0):
//   <dir>/f<seq>_tokens.i32   int32 [n]          the input token ids
//   <dir>/f<seq>_argmax.i32   int32 [n]          argmax of every position
//   <dir>/f<seq>_logits.f32   float32 [r, V]     logits of the last r = min(n, keep) positions
// and for each layer i selected by MOMETAL_QWEN4_DUMP_LAYERS:
//   <dir>/f<seq>_L<i>.f32          float32 [n, HC, D]  h after the layer
//   <dir>/f<seq>_L<i>_br_in.f16    half [n, D]         the attention / Gated DeltaNet input
//   <dir>/f<seq>_L<i>_br_out.f32   float32 [n, D]      its output
//   <dir>/f<seq>_L<i>_moe_in.f16   half [n, D]         the MoE input
//   <dir>/f<seq>_L<i>_moe_out.f32  float32 [n, D]      its output
void Qwen4Model::Impl::dump_files(const int* tokens, uint32_t M) {
    const size_t V = static_cast<size_t>(info.vocab_size);
    const bool first = dump.call_done == 0;
    const std::string base = dump.dir + "/f" + std::to_string(dump.seq);
    auto append = [&](const std::string& path, const void* data, size_t bytes) {
        FILE* f = std::fopen(path.c_str(), first ? "wb" : "ab");
        if (f == nullptr) throw std::runtime_error("qwen4: cannot write debug dump " + path);
        const size_t wrote = bytes == 0 ? 0 : std::fwrite(data, 1, bytes, f);
        std::fclose(f);
        if (wrote != bytes) throw std::runtime_error("qwen4: short write to " + path);
    };
    append(base + "_tokens.i32", tokens, size_t(M) * 4u);
    append(base + "_argmax.i32", [(id<MTLBuffer>)dump.argmax contents], size_t(M) * 4u);
    const uint32_t r0 = dump.first_kept(M);
    append(base + "_logits.f32", [(id<MTLBuffer>)dump.logits contents], size_t(M - r0) * V * 4u);
    for (size_t i = 0; i < layers.size(); ++i) {
        const int s = dump.slot[i];
        if (s < 0) continue;
        for (int k = 0; k < Dump::kKinds; ++k)
            append(base + "_L" + std::to_string(i) + Dump::kSuffix[k],
                   static_cast<const uint8_t*>([(id<MTLBuffer>)dump.act contents]) + dump.offset(s, k, M, dims),
                   dump.row_bytes(k, dims) * M);
    }
}

const float* Qwen4Model::forward(const int* tokens, int n_tokens, int* out_argmax, StepStats* stats) {
    Impl& I = *impl_;
    if (tokens == nullptr || n_tokens <= 0) throw std::invalid_argument("qwen4: forward needs at least one token");
    if (static_cast<int64_t>(I.pos) + n_tokens > I.ctx_limit)
        throw std::runtime_error("qwen4: the context would reach " + std::to_string(I.pos + n_tokens) + " tokens; the limit is " +
                                 std::to_string(I.ctx_limit) + " (max_seq_len)");
    for (int i = 0; i < n_tokens; ++i)
        if (tokens[i] < 0 || tokens[i] >= I.info.vocab_size)
            throw std::invalid_argument("qwen4: token id " + std::to_string(tokens[i]) + " outside the vocabulary");
    // Debug hook: with MOMETAL_QWEN4_DUMP=<existing directory>, every forward call also runs the final mixer and the LM head
    // on each of its positions and writes <dir>/f<k>_tokens.i32 (its input ids), <dir>/f<k>_argmax.i32 (the argmax of
    // every position) and <dir>/f<k>_logits.f32 (the logits of the last MOMETAL_QWEN4_DUMP_LAST positions, default 64),
    // k counting the calls dumped since the last reset() (0 for a prefill right after it). MOMETAL_QWEN4_DUMP_LAYERS=all
    // (or a list such as 0,3,39) adds h after each selected layer and the inputs and outputs of its branch and MoE. See
    // dump_files(). The extra work makes these calls slower; outputs and state are unchanged.
    const char* dump_dir = std::getenv("MOMETAL_QWEN4_DUMP");
    I.dump.dir = (dump_dir != nullptr) ? dump_dir : "";
    if (!I.dump.dir.empty()) {
        const char* last = std::getenv("MOMETAL_QWEN4_DUMP_LAST");
        I.dump.keep = last != nullptr ? static_cast<uint32_t>(std::max(0, std::atoi(last))) : 64u;
        // MOMETAL_QWEN4_DUMP_LAYERS: "all", or a comma-separated list of layer indices.
        I.dump.slot.assign(I.layers.size(), -1);
        I.dump.n_slots = 0;
        if (const char* lay = std::getenv("MOMETAL_QWEN4_DUMP_LAYERS"); lay != nullptr && *lay != 0) {
            const std::string spec = lay;
            std::vector<bool> sel(I.layers.size(), spec == "all");
            if (spec != "all") {
                size_t p = 0;
                while (p < spec.size()) {
                    const size_t q = std::min(spec.find(',', p), spec.size());
                    const int l = std::atoi(spec.substr(p, q - p).c_str());
                    if (l >= 0 && l < static_cast<int>(sel.size())) sel[static_cast<size_t>(l)] = true;
                    p = q + 1;
                }
            }
            for (size_t i = 0; i < sel.size(); ++i)
                if (sel[i]) I.dump.slot[i] = I.dump.n_slots++;
        }
        I.dump.call_n = static_cast<uint32_t>(n_tokens);
        I.dump.call_done = 0;
    }
    // MOMETAL_QWEN4_CHUNK=<n> (debug): prefill in chunks of at most n tokens instead of max_rows (2048).
    int chunk = static_cast<int>(I.dims.max_rows);
    if (const char* c = std::getenv("MOMETAL_QWEN4_CHUNK"); c != nullptr && std::atoi(c) > 0) chunk = std::min(chunk, std::atoi(c));
    double gpu_ms = 0.0;
    I.ensure_capacity(static_cast<uint32_t>(I.pos + n_tokens));
    I.prof_on = std::getenv("MOMETAL_QWEN4_PROFILE") != nullptr;
    std::fill(std::begin(I.prof_ms), std::end(I.prof_ms), 0.0);
    // With the ANE loaded, prefill runs two chunks at a time (run_pair) while at least ane_min tokens remain; the layer
    // activation dump and the stage profile run on the GPU only.
    const bool use_ane = I.ane != nullptr && I.dump.n_slots == 0 && !I.prof_on && std::getenv("MOMETAL_QWEN4_CHUNK") == nullptr;
    for (int done = 0; done < n_tokens;) {
        const int rem = n_tokens - done;
        if (use_ane && rem >= I.ane_min) {
            const int pair = std::min(rem, 2 * chunk);
            const int MA = (pair + 1) / 2, MB = pair - MA;
            I.ensure_capacity(static_cast<uint32_t>(I.pos + pair));
            I.run_pair(tokens + done, static_cast<uint32_t>(MA), static_cast<uint32_t>(MB), done + pair == n_tokens, &gpu_ms);
            done += pair;
            I.pos += pair;
            I.dump.call_done = static_cast<uint32_t>(done);
            continue;
        }
        const int M = std::min(rem, chunk);
        I.ensure_capacity(static_cast<uint32_t>(I.pos + M));
        I.run_chunk(tokens + done, static_cast<uint32_t>(M), done + M == n_tokens, &gpu_ms);
        done += M;
        I.pos += M;
        I.dump.call_done = static_cast<uint32_t>(done);
    }
    if (I.prof_on) {
        static const char* names[Impl::kProfCount] = {"tile", "ple", "hc mix", "gdn", "attn", "hc inject", "moe", "head"};
        std::fprintf(stderr, "[qwen4 profile] %d tokens, GPU ms:", n_tokens);
        for (int k = 0; k < Impl::kProfCount; ++k) std::fprintf(stderr, " %s %.2f", names[k], I.prof_ms[k]);
        std::fprintf(stderr, " | sum %.2f\n", gpu_ms);
    }
    if (!I.dump.dir.empty()) ++I.dump.seq;
    if (out_argmax != nullptr) *out_argmax = static_cast<int>(*static_cast<const uint32_t*>([(id<MTLBuffer>)I.argmax contents]));
    if (stats != nullptr) {
        stats->gpu_ms += gpu_ms;
        stats->tokens_processed += n_tokens;
    }
    return static_cast<const float*>([(id<MTLBuffer>)I.logits contents]);
}

int Qwen4Model::forward_greedy(int token, StepStats* stats) {
    int am = -1;
    forward(&token, 1, &am, stats);
    return am;
}

}  // namespace mi
