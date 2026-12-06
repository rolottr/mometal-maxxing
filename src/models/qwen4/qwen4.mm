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
//   qsa      kgen_qsa (src/models/qwen4/qwen4_qsa.mm): the indexer prep, scores, top-k and the sparse attention pass
//   decode   kgen_q4dec: the 1-row GEMV, the fused GDN core of 1..8 tokens, the 1-row output projections with the HC inject
//   verify   kgen_rows gemv_rows with the argmax epilogue (the LM head of a speculative verify call's rows), and the MTP
//            head's input fusion, embedding gather and accepted-row pick
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "qwen4.hpp"

#include "dflash.hpp"
#include "json.hpp"
#include "kgen.hpp"
#include "kgen_attn.hpp"
#include "kgen_attn_kv.hpp"
#include "kgen_dflash.hpp"
#include "kgen_dflash_rest.hpp"
#include "kgen_gdn_rest.hpp"
#include "kgen_head.hpp"
#include "kgen_norm.hpp"
#include "kgen_q4dec.hpp"
#include "metal_bind.hpp"
#include "mometal_fc.h"
#include "prefix_cache.hpp"
#include "spec_engine.hpp"
#include "state_bank.hpp"
#include "qwen4_ane.hpp"
#include "radix_kv.hpp"
#include "sampler.hpp"
#include "suffix_cache.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <filesystem>
#include <functional>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <thread>
#include <unistd.h>
#include <unordered_set>

namespace q4m {

namespace {

// Parameter structs, with the layouts the generated kernels declare (prelude(), gdn_rest_helpers(), attn_structs()).
struct QmmParams { uint32_t M, N, K, add_residual; };
struct QmmSkParams { uint32_t M, N, K, add_residual, sk; };
struct DFlashNormParams { uint32_t M, D; float eps; };
struct DFlashSkNormParams { uint32_t M, D, sk; float eps; };
struct DFlashConvParams { uint32_t M, D, group_size, stage; };
struct DFlashConvNormParams { uint32_t M, D, group_size, stage, norm_row_start; float eps; };
struct DFlashSkConvNormParams { uint32_t M, D, group_size, stage, norm_row_start, sk; float eps; };
struct DFlashKvWriteParams { uint32_t M, Hkv, D, pos_start, window; float rope_theta, eps; int32_t rope_offset; };
struct DFlashQkvPrepParams { uint32_t M, Hq, Hkv, D, pos_start; float rope_theta, eps; int32_t rope_offset; };
struct DFlashCaptureParams { uint32_t M, D, num_targets, slot_idx, src_row_off, dst_row_off; };
struct DFlashHiddenProjParams { uint32_t M, R, D; };
struct DFlashBsTopkParams { uint32_t M, K; };
struct GdnPrepRt { uint32_t M, Hk, Dk, Hv, C; float eps; };
struct GdnConvRt { uint32_t M, C; };
struct GdnRecRt { uint32_t M, Hk, Hv, Dk, Dv, C; };
struct GdnNormRt { uint32_t M, Hv, Dv; float eps; };
struct GdnWyRt { uint32_t M, Hk, Hv, Dk, Dv, num_chunks, sr_salt, flags; };
struct Q4GdnCoreRtHost { float eps_qk, eps_norm; uint32_t Dk, Dv, M, flush_keep, flags, _pad; };
struct ProjEditParams { uint32_t M, D, R, HC, slot_off, also_h; float scale; uint32_t _pad; };
struct VCompactParams { uint32_t V, max_cands; float margin, repeat_penalty; };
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

constexpr uint32_t UATTN_FLAG_HAS_GATE = 1u << 0, UATTN_FLAG_OUT_F16 = 1u << 1, UATTN_FLAG_Q_HALF_H8 = 1u << 2;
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

// Captures FP16 Qwen4 attn_hc outputs [M, D] into DFlash capture tensor [cap_rows, num_targets, D] (half).
std::string df_capture_f16_kernel(const std::string& name) {
    return "kernel void " + name +
           R"K((const device half4* src [[buffer(0)]], device half4* dst [[buffer(1)]],
    constant DFlashCaptureParams& p [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    const uint d4 = p.D >> 2;
    if (gid.x >= d4 || gid.y >= p.M) return;
    const ulong src_off = (ulong)(p.src_row_off + gid.y) * d4 + gid.x;
    const ulong dst_off = ((ulong)(p.dst_row_off + gid.y) * p.num_targets + p.slot_idx) * d4 + gid.x;
    dst[dst_off] = src[src_off];
})K";
}

// Exact top-K (K <= 32) over up to 256 rescored BitScreen candidates per row, emitting DFlashLogitCand [M, K] sorted descending.
// Grid: (1, M, 1), Threadgroup: (256, 1, 1).
std::string df_bs_topk_kernel(const std::string& name) {
    return R"K(struct DFlashBsTopkParams { uint M; uint K; };
kernel void )K" + name + R"K((
    const device float* Y [[buffer(0)]],
    const device uint* cands [[buffer(1)]],
    const device uint* cand_cnt [[buffer(2)]],
    device DFlashLogitCand* out_cands [[buffer(3)]],
    constant DFlashBsTopkParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgid.y;
    if (row >= p.M) return;
    const uint K = min(p.K, 32u);
    const uint cnt = min(cand_cnt[row], 256u);
    float v = -FLT_MAX;
    uint id = 0xFFFFFFFFu;
    if (tid < cnt) {
        const float raw = Y[(ulong)row * 256u + tid];
        if (is_finite(raw)) {
            v = raw;
            id = cands[(ulong)row * 256u + tid];
        }
    }
    df_warp_bitonic_sort32(v, id, lane, true);
    threadgroup float sm_v[8][32];
    threadgroup uint sm_id[8][32];
    if (lane < K) {
        sm_v[sg][lane] = v;
        sm_id[sg][lane] = id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float run_v = (lane < K) ? sm_v[0][lane] : -FLT_MAX;
        uint run_id = (lane < K) ? sm_id[0][lane] : 0xFFFFFFFFu;
        const uint rev = 31u - lane;
        for (uint s = 1u; s < 8u; ++s) {
            const float new_v = (rev < K) ? sm_v[s][rev] : -FLT_MAX;
            const uint new_id = (rev < K) ? sm_id[s][rev] : 0xFFFFFFFFu;
            if (df_cand_better(new_v, new_id, run_v, run_id)) {
                run_v = new_v;
                run_id = new_id;
            }
            df_warp_bitonic_merge32_desc(run_v, run_id, lane);
        }
        if (lane < K) {
            out_cands[(ulong)row * K + lane] = DFlashLogitCand{(run_id != 0xFFFFFFFFu) ? run_v : -INFINITY, run_id};
        }
    }
})K";
}

// Exact FP32 rank-R orthogonal/ablation projection on branch or MoE output Y [M, D]:
//   delta = -scale * B * (B^T * Y[m]),  Y[m] += delta
// When also_h != 0 (after fused moe.encode_inject), also updates H[m, s] += delta * INJ[m, s].
// Grid: (M, 1, 1), Threadgroup: (256, 1, 1). B_all stores transposed bases [slot, R, D] in float32.
std::string proj_edit_kernel(const std::string& name) {
    return R"K(#include <metal_stdlib>
using namespace metal;
struct ProjEditParams { uint M, D, R, HC, slot_off, also_h; float scale; uint _pad; };
kernel void )K" + name + R"K((
    device float* Y [[buffer(0)]],
    const device float* B_all [[buffer(1)]],
    device float* H [[buffer(2)]],
    const device float* INJ [[buffer(3)]],
    constant ProjEditParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint m = tgid;
    if (m >= p.M) return;
    const uint D = p.D, R = p.R, HC = p.HC;
    device float* yrow = Y + (ulong)m * D;
    const device float* B = B_all + (ulong)p.slot_off;

    threadgroup float s_part[32 * 8];
    threadgroup float s_c[32];

    for (uint r = 0u; r < R; ++r) {
        const device float* br = B + (ulong)r * D;
        float acc = 0.0f;
        for (uint d = tid * 4u; d < D; d += 1024u) {
            const float4 yv = *(const device float4*)(yrow + d);
            const float4 bv = *(const device float4*)(br + d);
            acc += dot(yv, bv);
        }
        const float sg_sum = simd_sum(acc);
        if (lane == 0u) s_part[r * 8u + sg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < R) {
        float tot = 0.0f;
        for (uint g = 0u; g < 8u; ++g) tot += s_part[lane * 8u + g];
        s_c[lane] = -p.scale * tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inj_v[8];
    if (p.also_h != 0u) {
        for (uint st = 0u; st < HC; ++st) inj_v[st] = INJ[m * HC + st];
    }
    for (uint d = tid * 4u; d < D; d += 1024u) {
        float4 delta = float4(0.0f);
        for (uint r = 0u; r < R; ++r) {
            const float4 bv = *(const device float4*)(B + (ulong)r * D + d);
            delta = fma(float4(s_c[r]), bv, delta);
        }
        *(device float4*)(yrow + d) += delta;
        if (p.also_h != 0u) {
            for (uint st = 0u; st < HC; ++st) {
                device float* hrow = H + ((ulong)m * HC + st) * D + d;
                *(device float4*)hrow += delta * inj_v[st];
            }
        }
    }
})K";
}

// GPU candidate compaction for sampled speculative verify: avoids scanning M * V FP32 logits on CPU.
// q4_vcompact_clear overlaps concurrently with lm_head (0 ms); q4_vcompact_scan reads row_max directly from vargmax.
std::string vcompact_kernels() {
    return R"K(#include <metal_stdlib>
using namespace metal;
struct LogitCand { float val; uint id; };
struct VCompactParams { uint V, max_cands; float margin, repeat_penalty; };
inline bool vc_is_finite(float x) { return (as_type<uint>(x) & 0x7F800000u) != 0x7F800000u; }

kernel void q4_vcompact_clear(device uint* cand_cnt [[buffer(0)]], constant uint& M [[buffer(1)]],
                              uint tid [[thread_index_in_threadgroup]]) {
    if (tid < M) cand_cnt[tid] = 0u;
}

kernel void q4_vcompact_scan(
    const device float* logits [[buffer(0)]],
    const device uint* vargmax [[buffer(1)]],
    device LogitCand* cands [[buffer(2)]],
    device atomic_uint* cand_cnt [[buffer(3)]],
    constant VCompactParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size [[threads_per_threadgroup]],
    uint2 n_tg [[threadgroups_per_grid]]) {
    constexpr uint LOCAL_CAP = 256u;
    threadgroup LogitCand s_cands[LOCAL_CAP];
    threadgroup atomic_uint s_cnt;
    threadgroup uint s_base;

    if (tid == 0u) atomic_store_explicit(&s_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = tgid.y;
    const device float* lr = logits + (ulong)row * p.V;
    const uint am = vargmax[row];
    const float rm = (am < p.V) ? lr[am] : -INFINITY;
    const float rp = p.repeat_penalty;
    float cut;
    if (rp > 1.0f) {
        cut = ((rm > 0.0f) ? (rm / rp) : (rm * rp)) - p.margin;
    } else if (rp > 0.0f && rp < 1.0f) {
        const float t = rm - p.margin;
        cut = (t > 0.0f) ? (t * rp) : (t / rp);
    } else {
        cut = rm - p.margin;
    }

    device LogitCand* cr = cands + (ulong)row * p.max_cands;
    const uint stride = tg_size.x * n_tg.x;
    if (vc_is_finite(rm)) {
        for (uint i = tgid.x * tg_size.x + tid; i < p.V; i += stride) {
            const float v = lr[i];
            if (vc_is_finite(v) && v >= cut) {
                const uint local_slot = atomic_fetch_add_explicit(&s_cnt, 1u, memory_order_relaxed);
                if (local_slot < LOCAL_CAP) {
                    s_cands[local_slot].val = v;
                    s_cands[local_slot].id = i;
                } else {
                    const uint slot = atomic_fetch_add_explicit(&cand_cnt[row], 1u, memory_order_relaxed);
                    if (slot < p.max_cands) {
                        cr[slot].val = v;
                        cr[slot].id = i;
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n = min(atomic_load_explicit(&s_cnt, memory_order_relaxed), LOCAL_CAP);
    if (n > 0u) {
        if (tid == 0u) s_base = atomic_fetch_add_explicit(&cand_cnt[row], n, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint gbase = s_base;
        for (uint j = tid; j < n; j += tg_size.x) {
            const uint slot = gbase + j;
            if (slot < p.max_cands) cr[slot] = s_cands[j];
        }
    }
})K";
}

id<MTLLibrary> compile_library(id<MTLDevice> dev, const std::string& src, const char* what) {
    return (id<MTLLibrary>)mi::MetalContext::compile_source_cached(
        dev, std::string("qwen4_") + (what ? what : "kgen"), src);
}

id make_pipeline(id<MTLDevice> dev, id<MTLLibrary> lib, const std::string& name, uint32_t imm_mask = 0u, bool tg_mult32 = true) {
    return mi::MetalContext::pipeline_cached(
        dev, "qwen4_kgen", lib, name, mi::PipelineHints::immutable_buffers(imm_mask, tg_mult32));
}

id make_tfc_pipeline(id<MTLDevice> dev, id<MTLLibrary> lib, const std::string& name,
                     const std::vector<std::pair<uint32_t, uint32_t>>& u32_consts,
                     const std::vector<std::pair<uint32_t, bool>>& bool_consts = {},
                     uint32_t imm_mask = 0u, bool tg_mult32 = true) {
    @autoreleasepool {
        MTLFunctionConstantValues* fcv = [[MTLFunctionConstantValues alloc] init];
        for (const auto& [idx, val] : u32_consts) {
            uint32_t v = val;
            [fcv setConstantValue:&v type:MTLDataTypeUInt atIndex:idx];
        }
        for (const auto& [idx, val] : bool_consts) {
            bool b = val;
            [fcv setConstantValue:&b type:MTLDataTypeBool atIndex:idx];
        }
        NSError* err = nil;
        NSString* ns = [NSString stringWithUTF8String:name.c_str()];
        id<MTLFunction> fn = [lib newFunctionWithName:ns constantValues:fcv error:&err];
        if (!fn) {
            std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown error";
            throw std::runtime_error("qwen4: failed to specialize TFC kernel " + name + ": " + msg);
        }
        MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
        desc.computeFunction = fn;
        desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = tg_mult32 ? YES : NO;
        for (uint32_t b = 0; b < 31u; ++b) {
            if ((imm_mask >> b) & 1u) desc.buffers[b].mutability = MTLMutabilityImmutable;
        }
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithDescriptor:desc options:0 reflection:nil error:&err];
        if (!pso) {
            std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown error";
            throw std::runtime_error("qwen4: failed to build TFC pipeline " + name + ": " + msg);
        }
        return pso;
    }
}

// The KV split count of an attention pass: a roofline model of the pass and the combine (qwen38.mm choose_split_kv).
uint32_t choose_splits(uint32_t kv_len, uint32_t Q_batch, uint32_t Hq, uint32_t Hkv, uint32_t D, uint32_t gpu_cores, double bw_gbs,
                       uint32_t max_split_slots, uint32_t BQ, uint32_t kv_bits = 16u) {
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
    const double kv_row_bytes = (kv_bits == 16u) ? (double(D) * 2.0) : ((kv_bits == 8u) ? (double(D) + 16.0) : (double(D) * 0.5 + 16.0));
    const double bytes_kv_total = 2.0 * double(Hkv) * double(kv_len) * kv_row_bytes;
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
    id ab8 = nil, ab16 = nil, head_max = nil, head_mma8 = nil, argmax2 = nil, copy = nil;
    __strong id head_rows_m[5] = {};   // MR in {2, 3, 4, 8, 16}
    uint32_t head_n = 0, head_k = 0;
    id gdn_prework = nil, gdn_conv = nil, gdn_rec = nil, gdn_norm = nil, gdn_wy_factor = nil, gdn_wy_rec = nil;
    id q_prep = nil, combine = nil, kv_prep = nil, attn_2d = nil;
    // Decode: fused GDN core (M <= kDecodeRows), output projections with HC inject, and fused multi-segment input GEMVs.
    id gdn_core = nil, gdn_core_512_p1 = nil, gdn_core_512_p2 = nil;
    id gdn_in = nil, attn_in3 = nil, attn_in_dense = nil, attn_in_sparse = nil, attn_dec = nil, attn_dec_m2 = nil, attn_prep = nil;
    uint32_t gdn_core_tg = 32u * kgen::Q4D_GDN_SG;
    id gdn_in_m2 = nil, attn_in3_m2 = nil, attn_in_dense_m2 = nil, attn_in_sparse_m2 = nil;   // M = 2 fused input GEMV
    id gdn_in_m8 = nil, attn_in3_m8 = nil, attn_in_dense_m8 = nil, attn_in_sparse_m8 = nil;   // M = 3..8 fused register-MMA input
    uint32_t gdn_in_m8_bn = 32u, attn_in3_m8_bn = 32u, attn_in_qsa_m8_bn = 32u;
    id kv_copy_page = nil, kv_paged_transfer = nil;   // paged KV COW copy and MICACHE3 transfer
    uint32_t g1_r = kG1R, g1_nsg = kG1NSG;
    struct OutInjSet {
        uint32_t k = 0;
        __strong id pso1 = nil;
        __strong id pso_m[3] = {};   // MR in {2, 3, 8} (128-thread fallback)
        __strong id pso_m8 = nil;    // M = 3..8 register-MMA with fused HC inject
        uint32_t m8_bn = 16u;
    };
    static constexpr uint32_t kOutInjMr[3] = {2, 3, 8};
    static constexpr uint32_t kHeadRowsMr[5] = {2, 3, 4, 8, 16};
    static uint32_t head_bucket(uint32_t M) { return (M <= 2u) ? 0u : (M <= 3u ? 1u : (M <= 4u ? 2u : (M <= 8u ? 3u : 4u))); }
    uint32_t out_inj_n = 0;
    std::vector<OutInjSet> out_inj;   // (in features, pipelines): Hv Dv (GDN out_proj) and Hq Dh (o_proj)
    id tr_h2h = nil, tr_h2f = nil;   // kgen_ane transposes between token-major rows and the ANE's [channel][token] planes
    // Scratch. The attention buffers alias recurrent ones: the two branches never run at the same time.
    id qkv = nil, z = nil, a = nil, b = nil, qkvc = nil, q = nil, k = nil, g = nil, beta = nil, yg = nil, gn = nil;
    id split_o = nil, split_lse = nil, parts = nil, dummy = nil, wy_decay = nil;
    mutable Qsa qsa;   // keeps scratch and pipelines; encode_* run from const paths
    bool has_qsa = false;

    // LM head on M <= kVerifyRows rows (head_mma_max for M = 3..8, gemv_rows otherwise, then argmax2 per row).
    void head_rows_impl(id<MTLComputeCommandEncoder> enc, const Q4W& head, id x, size_t x_off, id logits, size_t logits_off,
                        id argmax_out, size_t argmax_off, uint32_t M, uint32_t parts_row0, bool write_logits) const {
        if (head_rows_m[0] == nil || head.out != head_n || head.in != head_k)
            throw std::runtime_error("qwen4: the LM head kernels were not generated for this weight");
        if (parts_row0 + M > kVerifyRows) throw std::runtime_error("qwen4: LM head rows past the argmax scratch");
        const bool use_mma8 = (M >= 3u && M <= 8u && head_mma8 != nil);
        const uint32_t n_tg = use_mma8 ? (head.out / 32u) : ceil_div(head.out, 8u);
        const size_t parts_off = size_t(parts_row0) * ceil_div(head.out, 8u) * 8u;   // ArgmaxOut is 8 bytes
        const QmmParams qp{M, head.out, head.in, write_logits ? 0u : 1u};
        id pso = use_mma8 ? head_mma8 : ((M == 1u) ? head_max : head_rows_m[head_bucket(M)]);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
        bind_buffers(enc, {head.w, head.s, head.b, {x, x_off}, {logits, logits_off}, {parts, parts_off}});
        [enc setBytes:&qp length:sizeof(qp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1)
            threadsPerThreadgroup:use_mma8 ? MTLSizeMake(256, 1, 1) : MTLSizeMake(32, 4, 1)];
        barrier(enc);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)argmax2];
        bind_buffers(enc, {{parts, parts_off}, {argmax_out, argmax_off}});
        [enc setBytes:&n_tg length:sizeof(n_tg) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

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
    if (d.kv_bits != 16u && d.kv_bits != 8u && d.kv_bits != 4u)
        throw std::runtime_error("qwen4: unsupported kv_bits (expected 16, 8, or 4)");
    if (!d.paged_kv && d.kv_bits != 16u)
        throw std::runtime_error("qwen4: flat KV cache supports 16-bit only (enable paged_kv for 8-bit or 4-bit)");
    if (d.max_rows == 0 || d.max_rows % 64u != 0 || (!d.paged_kv && d.kv_capacity == 0))
        throw std::runtime_error("qwen4: max_rows must be a positive multiple of 64 and kv_capacity positive");
    const auto t0 = std::chrono::steady_clock::now();

    // Library 1: linear sets, a/b projections, LM head argmax, row copy.
    constexpr uint32_t roles = (1u << kgen::LIN2_ST) | (1u << kgen::LIN8_ST) |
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
                 kgen::argmax2("q4_argmax2") + "\n\n" + copy_f32_kernel("q4_copy_f32") + "\n";
    // LM head: gemv1 with the argmax epilogue for one row; head_mma_max for 4..8 rows; offline TFC gemv_q4_m{2..16} otherwise.
    std::string head_name, head_mma_name;
    if (head != nullptr) {
        if (head->in != d.D || head->out % 8u != 0u) throw std::runtime_error("qwen4: lm_head must be [V, hidden] with V % 8 == 0");
        I.head_n = head->out;
        I.head_k = head->in;
        head_name = "q4_head_max_n" + std::to_string(head->out) + "_k" + std::to_string(head->in);
        L1.source += "\n\n" + kgen::gemv1(head_name, head->out, head->in, 1, 1, "argmax") + "\n";
        if (head->out % 32u == 0u && head->in % 64u == 0u) {
            head_mma_name = "q4_head_mma8_n" + std::to_string(head->out) + "_k" + std::to_string(head->in);
            L1.source += "\n" + kgen::head_mma_max(head_mma_name, head->out, head->in, aligned16(*head)) + "\n";
        }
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

    // Library 3: KV prep and the 24-row attention pass (flat FP16 or paged KV16/KV8/KV4).
    const uint32_t ak_roles = d.paged_kv ? ((1u << kgen::AK_KV_PREP_SEQ) | (1u << kgen::AK_2D))
                                         : ((1u << kgen::AK_KV_PREP_FLAT_SEQ) | (1u << kgen::AK_FLAT_2D));
    const kgen::Library L3 = kgen::attn_kv_library(d.kv_bits, d.Hq, d.Hkv, d.Dh, d.rotary_dim, ak_roles, &why);
    if (L3.source.empty()) throw std::runtime_error("qwen4: attention shape not supported by the generator: " + why);

    // Library 4: Q prep and the split combine.
    const std::string L4 = join_src({kgen::prelude(), kgen::attn_structs(), kgen::attn_q_prep("q4_q_prep", d.Dh, false),
                                            kgen::attn_combine("q4_attn_combine", d.Dh)});

    // Library 5: decode kernels: the fused GDN core (1..kDecodeRows tokens), the 1-row output projections D x (Hv Dv) and
    // D x (Hq Dh) with the HC inject epilogue, fused 1-row GDN & attention input projections, dedicated GQA FlashDecoding
    // pass for M <= kDecodeRows, paged KV COW/transfer kernels, and a 1-row GEMV per linear shape.
    I.out_inj_n = d.D;
    std::vector<uint32_t> inj_k = {d.Hv * d.Dv};
    if (d.Hq * d.Dh != d.Hv * d.Dv) inj_k.push_back(d.Hq * d.Dh);
    auto inj_name = [](uint32_t k) { return "q4d_out_inj_k" + std::to_string(k); };
    auto inj_m_name = [](uint32_t k, uint32_t mr) { return "q4d_out_inj_m" + std::to_string(mr) + "_k" + std::to_string(k); };
    auto inj_m8_name = [](uint32_t k) { return "q4d_out_inj_mma8_k" + std::to_string(k); };
    std::vector<std::string> l5 = {kgen::prelude(), kgen::gemv_helpers(), kgen::attn_structs(), kgen::q4d_helpers(),
                                   kgen::q4d_gdn_core("q4d_gdn_core", gs, d.gate_sigmoid),
                                   kgen::q4d_gdn_core_512("q4d_gdn_core_512", gs, d.gate_sigmoid),
                                   kgen::q4d_gdn_core_512_p1("q4d_gdn_core_512_p1", gs),
                                   kgen::q4d_gdn_core_512_p2("q4d_gdn_core_512_p2", gs, d.gate_sigmoid),
                                   kgen::q4d_attn_dec("q4d_attn_dec", d.Hq, d.Hkv, d.Dh, d.kv_bits, d.paged_kv),
                                   kgen::q4d_attn_dec_m2("q4d_attn_dec_m2", d.Hq, d.Hkv, d.Dh, d.kv_bits, d.paged_kv),
                                   kgen::q4d_attn_prep("q4d_attn_prep", d.Hq, d.Hkv, d.Dh, d.qsa ? d.qsa_dims.IH : 0u,
                                                       d.qsa ? d.qsa_dims.compress : 0u, d.kv_bits, d.paged_kv, d.bkeys_f16)};
    if (d.paged_kv) {
        l5.push_back(kgen::q4d_kv_copy_page("q4d_kv_copy_page", d.Hkv, d.Dh, d.kv_bits, d.bkeys_f16));
        l5.push_back(kgen::q4d_kv_paged_transfer("q4d_kv_paged_transfer", d.Hkv, d.Dh, d.kv_bits, d.bkeys_f16));
    }
    auto pick_seg_tn = [](const std::vector<uint32_t>& segs, uint32_t K) -> uint32_t {
        if (K % 64u != 0u) return 0u;
        for (uint32_t tn : {4u, 2u, 1u}) {
            bool ok = true;
            for (uint32_t n : segs) ok = ok && (n > 0u && (n % (8u * tn) == 0u));
            if (ok) return tn;
        }
        return 0u;
    };
    auto add_seg_m8 = [&](const std::string& name, const std::vector<uint32_t>& segs, uint32_t tn) {
        kgen::GemmNb g;
        g.name = name; g.K = d.D; g.NW = 1u; g.TN = tn; g.NB = 1u; g.epi = "store"; g.aligned = false; g.KS = 8u; g.SK = 1u;
        g.segs = segs;
        l5.push_back(kgen::gemm_q4_nb(g));
    };
    const uint32_t g1_blk = I.g1_r * I.g1_nsg;
    const bool has_gdn_in = (d.C() % g1_blk == 0u && (d.Hv * d.Dv) % g1_blk == 0u && d.Hv % g1_blk == 0u);
    const std::vector<uint32_t> gdn_segs = {d.C(), d.Hv * d.Dv, d.Hv, d.Hv};
    const uint32_t gdn_m8_tn = pick_seg_tn(gdn_segs, d.D);
    if (has_gdn_in) {
        l5.push_back(kgen::q4d_gemv4("q4d_gdn_in", d.C(), d.Hv * d.Dv, d.Hv, d.Hv, d.D, I.g1_r, I.g1_nsg));
        l5.push_back(kgen::q4d_gemv4_m("q4d_gdn_in_m2", d.C(), d.Hv * d.Dv, d.Hv, d.Hv, d.D, I.g1_r, I.g1_nsg, 2u));
    }
    if (gdn_m8_tn > 0u) {
        I.gdn_in_m8_bn = 8u * gdn_m8_tn;
        add_seg_m8("q4d_gdn_in_m8", gdn_segs, gdn_m8_tn);
    }
    const uint32_t qn = 2u * d.Hq * d.Dh, kvn = d.Hkv * d.Dh;
    const bool has_attn_in3 = (qn % g1_blk == 0u && kvn % g1_blk == 0u);
    const std::vector<uint32_t> attn3_segs = {qn, kvn, kvn};
    const uint32_t attn3_m8_tn = pick_seg_tn(attn3_segs, d.D);
    if (has_attn_in3) {
        l5.push_back(kgen::q4d_gemv4("q4d_attn_in3", qn, kvn, kvn, 0u, d.D, I.g1_r, I.g1_nsg));
        l5.push_back(kgen::q4d_gemv4_m("q4d_attn_in3_m2", qn, kvn, kvn, 0u, d.D, I.g1_r, I.g1_nsg, 2u));
    }
    if (attn3_m8_tn > 0u) {
        I.attn_in3_m8_bn = 8u * attn3_m8_tn;
        add_seg_m8("q4d_attn_in3_m8", attn3_segs, attn3_m8_tn);
    }
    const bool has_attn_in_qsa = has_attn_in3 && d.qsa && (d.qsa_dims.ID % g1_blk == 0u) &&
                                 (((d.qsa_dims.IH + 1u) * d.qsa_dims.ID) % g1_blk == 0u);
    const std::vector<uint32_t> attn_dense_segs = {qn, kvn, kvn, d.qsa ? d.qsa_dims.ID : 0u};
    const std::vector<uint32_t> attn_sparse_segs = {qn, kvn, kvn, d.qsa ? (d.qsa_dims.IH + 1u) * d.qsa_dims.ID : 0u};
    const uint32_t attn_qsa_m8_tn = d.qsa ? std::min(pick_seg_tn(attn_dense_segs, d.D), pick_seg_tn(attn_sparse_segs, d.D)) : 0u;
    if (has_attn_in_qsa) {
        l5.push_back(kgen::q4d_gemv4("q4d_attn_in_dense", qn, kvn, kvn, d.qsa_dims.ID, d.D, I.g1_r, I.g1_nsg));
        l5.push_back(kgen::q4d_gemv4("q4d_attn_in_sparse", qn, kvn, kvn, (d.qsa_dims.IH + 1u) * d.qsa_dims.ID, d.D, I.g1_r, I.g1_nsg));
        l5.push_back(kgen::q4d_gemv4_m("q4d_attn_in_dense_m2", qn, kvn, kvn, d.qsa_dims.ID, d.D, I.g1_r, I.g1_nsg, 2u));
        l5.push_back(kgen::q4d_gemv4_m("q4d_attn_in_sparse_m2", qn, kvn, kvn, (d.qsa_dims.IH + 1u) * d.qsa_dims.ID, d.D, I.g1_r, I.g1_nsg, 2u));
    }
    if (attn_qsa_m8_tn > 0u) {
        I.attn_in_qsa_m8_bn = 8u * attn_qsa_m8_tn;
        add_seg_m8("q4d_attn_in_dense_m8", attn_dense_segs, attn_qsa_m8_tn);
        add_seg_m8("q4d_attn_in_sparse_m8", attn_sparse_segs, attn_qsa_m8_tn);
    }
    for (uint32_t k : inj_k) {
        l5.push_back(kgen::q4d_gemv(inj_name(k), I.out_inj_n, k, I.g1_r, I.g1_nsg, d.hc));
        for (uint32_t mr : Impl::kOutInjMr)
            l5.push_back(kgen::q4d_gemv_rows_inj(inj_m_name(k, mr), I.out_inj_n, k, mr, d.hc));
        if (I.out_inj_n % 16u == 0u && k % 64u == 0u)
            l5.push_back(kgen::q4d_mma_out_inj_m8(inj_m8_name(k), I.out_inj_n, k, d.hc, 2u));
    }
    auto g_name = [](uint32_t n, uint32_t k) { return "q4d_g1_n" + std::to_string(n) + "_k" + std::to_string(k); };
    {
        std::vector<std::pair<uint32_t, uint32_t>> nk;
        for (const auto& sh : shapes)
            if (std::find(nk.begin(), nk.end(), std::make_pair(sh.N, sh.K)) == nk.end()) nk.emplace_back(sh.N, sh.K);
        for (const auto& [n, k] : nk) l5.push_back(kgen::q4d_gemv(g_name(n, k), n, k, I.g1_r, I.g1_nsg, 0));
    }
    const std::string L5 = join_src(l5);

    @autoreleasepool {
        // Compile all 5 generated libraries concurrently across threads.
        id<MTLLibrary> lib1 = nil, lib2 = nil, lib3 = nil, lib4 = nil, lib5 = nil;
        std::exception_ptr ex2, ex3, ex4, ex5;
        auto run_compile = [&](__strong id<MTLLibrary>& out, const std::string& src, const char* what, std::exception_ptr& ex) {
            return std::thread([&, what]() {
                @autoreleasepool {
                    try {
                        out = compile_library(dev, src, what);
                    } catch (...) {
                        ex = std::current_exception();
                    }
                }
            });
        };
        std::thread t2 = run_compile(lib2, L2, "recurrent layer", ex2);
        std::thread t3 = run_compile(lib3, L3.source, "attention (flat KV16)", ex3);
        std::thread t4 = run_compile(lib4, L4, "attention (Q prep, combine)", ex4);
        std::thread t5 = run_compile(lib5, L5, "decode", ex5);
        std::exception_ptr ex1;
        try {
            lib1 = compile_library(dev, L1.source, "linear");
        } catch (...) {
            ex1 = std::current_exception();
        }
        t2.join();
        t3.join();
        t4.join();
        t5.join();
        for (const std::exception_ptr& e : {ex1, ex2, ex3, ex4, ex5})
            if (e) std::rethrow_exception(e);

        for (const auto& s : shapes) {
            Impl::LinSet set;
            set.n = s.N;
            set.k = s.K;
            set.a16 = s.a16;
            for (int r = 0; r < kgen::LIN_COUNT; ++r)
                if ((s.roles >> r) & 1u) set.pso[r] = make_pipeline(dev, lib1, kgen::linear_name(r, s.N, s.K, s.a16), 0x7u);
            I.lins.push_back(set);
        }
        I.ab8 = make_pipeline(dev, lib1, ab8_name, 0x3Fu);
        I.ab16 = make_pipeline(dev, lib1, ab16_name, 0x3Fu);
        I.argmax2 = make_pipeline(dev, lib1, "q4_argmax2", 0x0u);
        I.copy = make_pipeline(dev, lib1, "q4_copy_f32", 0x0u, /*tg_mult32=*/false);
        id<MTLLibrary> tfc_lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_ops_m30.metallib");
        if (tfc_lib != nil) {
            I.tr_h2h = make_pipeline(dev, tfc_lib, "tfc_ane_transpose_f16_f16", 0x0u);
            I.tr_h2f = make_pipeline(dev, tfc_lib, "tfc_ane_transpose_f16_f32", 0x0u);
        } else {
            // Fallback if built without offline Metal toolchain
            id<MTLLibrary> tr_lib = (id<MTLLibrary>)mi::MetalContext::compile_source_cached(
                dev, "tfc_ane_tr",
                "#include <metal_stdlib>\nusing namespace metal;\n"
                "struct TfcAneTransposeRt{uint R;uint C;uint ss;uint ds;};\n"
                "template<typename S,typename D> kernel void tr(const device S* s[[buffer(0)]],device D* d[[buffer(1)]],"
                "constant TfcAneTransposeRt& p[[buffer(2)]],uint2 tg[[threadgroup_position_in_grid]],uint2 t[[thread_position_in_threadgroup]]){"
                "threadgroup float tile[32][33];uint c0=tg.x*32u,r0=tg.y*32u;"
                "for(uint i=t.y;i<32u;i+=8u){uint r=r0+i,c=c0+t.x;if(r<p.R&&c<p.C)tile[i][t.x]=float(s[ulong(r)*p.ss+c]);}"
                "threadgroup_barrier(mem_flags::mem_threadgroup);"
                "for(uint i=t.y;i<32u;i+=8u){uint c=c0+i,r=r0+t.x;if(r<p.R&&c<p.C)d[ulong(c)*p.ds+r]=D(tile[t.x][i]);}}\n"
                "template [[host_name(\"tfc_ane_transpose_f16_f16\")]] kernel void tr<half,half>(const device half*,device half*,constant TfcAneTransposeRt&,uint2,uint2);\n"
                "template [[host_name(\"tfc_ane_transpose_f16_f32\")]] kernel void tr<half,float>(const device half*,device float*,constant TfcAneTransposeRt&,uint2,uint2);\n");
            I.tr_h2h = make_pipeline(dev, tr_lib, "tfc_ane_transpose_f16_f16", 0x0u);
            I.tr_h2f = make_pipeline(dev, tr_lib, "tfc_ane_transpose_f16_f32", 0x0u);
        }
        if (head != nullptr) {
            I.head_max = make_pipeline(dev, lib1, head_name, 0x7u);
            if (!head_mma_name.empty()) I.head_mma8 = make_pipeline(dev, lib1, head_mma_name, 0x7u);
            if (tfc_lib == nil) throw std::runtime_error("qwen4: embedded tfc_ops_m30.metallib unavailable for LM head rows");
            const bool head_a16 = aligned16(*head);
            for (uint32_t bi = 0; bi < 5u; ++bi) {
                const uint32_t mr = Impl::kHeadRowsMr[bi];
                I.head_rows_m[bi] = make_tfc_pipeline(
                    dev, tfc_lib, "tfc_gemv_q4_m" + std::to_string(mr),
                    {{mi::fc::FC_DIM_N, head->out}, {mi::fc::FC_DIM_K, head->in}, {mi::fc::FC_EPILOGUE, 1u}},
                    {{mi::fc::FC_ALIGNED16, head_a16}, {mi::fc::FC_ADD_RESIDUAL, false}, {mi::fc::FC_SKIP_LOGITS, false}},
                    0x7u, true);
            }
        }

        I.gdn_prework = make_pipeline(dev, lib2, n_pre, 0x2u);
        I.gdn_conv = make_pipeline(dev, lib2, n_conv, 0x0u, /*tg_mult32=*/false);
        I.gdn_rec = make_pipeline(dev, lib2, n_rec, 0x0u);
        I.gdn_norm = make_pipeline(dev, lib2, n_norm, 0x4u);
        I.gdn_wy_factor = make_pipeline(dev, lib2, n_wyf, 0x0u);
        I.gdn_wy_rec = make_pipeline(dev, lib2, n_wyr, 0x0u);

        auto ak = [&](int role, uint32_t imm) { return make_pipeline(dev, lib3, kgen::attn_kv_name(role, d.kv_bits, d.Hq, d.Hkv, d.Dh), imm); };
        I.kv_prep = ak(d.paged_kv ? kgen::AK_KV_PREP_SEQ : kgen::AK_KV_PREP_FLAT_SEQ, 0x4u);
        I.attn_2d = ak(d.paged_kv ? kgen::AK_2D : kgen::AK_FLAT_2D, 0x0u);
        if ([(id<MTLComputePipelineState>)I.attn_2d maxTotalThreadsPerThreadgroup] < 192u)
            throw std::runtime_error("qwen4: the attention pass needs 192 threads per threadgroup");

        I.q_prep = make_pipeline(dev, lib4, "q4_q_prep", 0x2u);
        I.combine = make_pipeline(dev, lib4, "q4_attn_combine", 0x0u);

        I.gdn_core = make_pipeline(dev, lib5, "q4d_gdn_core", 0x04C2u);  // static weights only: conv_w(1), A_log(6), dt_bias(7), norm(10)
        I.gdn_core_tg = 32u * kgen::Q4D_GDN_SG;
        const bool force_gdn_512 = (std::getenv("MOMETAL_QWEN4_GDN_512") != nullptr);
        if (force_gdn_512 || [(id<MTLComputePipelineState>)I.gdn_core maxTotalThreadsPerThreadgroup] < I.gdn_core_tg) {
            I.gdn_core = make_pipeline(dev, lib5, "q4d_gdn_core_512", 0x04C2u);
            I.gdn_core_512_p1 = make_pipeline(dev, lib5, "q4d_gdn_core_512_p1", 0x00C2u);
            I.gdn_core_512_p2 = make_pipeline(dev, lib5, "q4d_gdn_core_512_p2", 0x0004u);
            I.gdn_core_tg = 32u * kgen::Q4D_GDN_SG_FALLBACK;
        }
        I.attn_dec = make_pipeline(dev, lib5, "q4d_attn_dec", 0x0u);
        I.attn_dec_m2 = make_pipeline(dev, lib5, "q4d_attn_dec_m2", 0x0u);
        I.attn_prep = make_pipeline(dev, lib5, "q4d_attn_prep", 0x0C18u); // static weights only: q/k_norm(3..4), qsa_q/k_ln(10..11)
        if (d.paged_kv) {
            I.kv_copy_page = make_pipeline(dev, lib5, "q4d_kv_copy_page", 0x0u);
            I.kv_paged_transfer = make_pipeline(dev, lib5, "q4d_kv_paged_transfer", 0x0u);
        }
        auto check_tg256 = [](__strong id& p) {
            if (p != nil && [(id<MTLComputePipelineState>)p maxTotalThreadsPerThreadgroup] < 256u) p = nil;
        };
        if (has_gdn_in) {
            I.gdn_in = make_pipeline(dev, lib5, "q4d_gdn_in", 0x0FFFu);
            I.gdn_in_m2 = make_pipeline(dev, lib5, "q4d_gdn_in_m2", 0x0FFFu);
        }
        if (gdn_m8_tn > 0u) {
            I.gdn_in_m8 = make_pipeline(dev, lib5, "q4d_gdn_in_m8", 0x0FFFu);
            check_tg256(I.gdn_in_m8);
        }
        if (has_attn_in3) {
            I.attn_in3 = make_pipeline(dev, lib5, "q4d_attn_in3", 0x01FFu);
            I.attn_in3_m2 = make_pipeline(dev, lib5, "q4d_attn_in3_m2", 0x01FFu);
        }
        if (attn3_m8_tn > 0u) {
            I.attn_in3_m8 = make_pipeline(dev, lib5, "q4d_attn_in3_m8", 0x01FFu);
            check_tg256(I.attn_in3_m8);
        }
        if (has_attn_in_qsa) {
            I.attn_in_dense = make_pipeline(dev, lib5, "q4d_attn_in_dense", 0x0FFFu);
            I.attn_in_sparse = make_pipeline(dev, lib5, "q4d_attn_in_sparse", 0x0FFFu);
            I.attn_in_dense_m2 = make_pipeline(dev, lib5, "q4d_attn_in_dense_m2", 0x0FFFu);
            I.attn_in_sparse_m2 = make_pipeline(dev, lib5, "q4d_attn_in_sparse_m2", 0x0FFFu);
        }
        if (attn_qsa_m8_tn > 0u) {
            I.attn_in_dense_m8 = make_pipeline(dev, lib5, "q4d_attn_in_dense_m8", 0x0FFFu);
            I.attn_in_sparse_m8 = make_pipeline(dev, lib5, "q4d_attn_in_sparse_m8", 0x0FFFu);
            check_tg256(I.attn_in_dense_m8);
            check_tg256(I.attn_in_sparse_m8);
        }
        for (uint32_t k : inj_k) {
            Impl::OutInjSet set;
            set.k = k;
            set.pso1 = make_pipeline(dev, lib5, inj_name(k), 0x7u);
            for (uint32_t bi = 0; bi < 3u; ++bi)
                set.pso_m[bi] = make_pipeline(dev, lib5, inj_m_name(k, Impl::kOutInjMr[bi]), 0x7u);
            if (I.out_inj_n % 16u == 0u && k % 64u == 0u) {
                set.pso_m8 = make_pipeline(dev, lib5, inj_m8_name(k), 0x7u);
                check_tg256(set.pso_m8);
                set.m8_bn = 16u;
            }
            I.out_inj.push_back(std::move(set));
        }
        for (Impl::LinSet& ls : I.lins) ls.g1 = make_pipeline(dev, lib5, g_name(ls.n, ls.k), 0x7u);
        if ([(id<MTLComputePipelineState>)I.gdn_core maxTotalThreadsPerThreadgroup] < I.gdn_core_tg)
            throw std::runtime_error("qwen4: the GDN decode core needs " + std::to_string(I.gdn_core_tg) + " threads per threadgroup");
        if ([(id<MTLComputePipelineState>)I.attn_dec maxTotalThreadsPerThreadgroup] < 32u * (d.Hq / d.Hkv))
            throw std::runtime_error("qwen4: the attention decode kernel needs more threads per threadgroup");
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
        qd.kv_bits = d.kv_bits;
        qd.paged = d.paged_kv;
        qd.bkeys_f16 = d.bkeys_f16;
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
    I.parts = I.buffer(size_t(kVerifyRows) * std::max(1u, ceil_div(I.head_n, 8u)) * 8);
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

GdnVerify Branches::new_gdn_verify() {
    const BranchDims& d = impl_->d;
    const size_t C = d.C();
    const size_t tape_row = size_t(d.Hk) * d.Dk + size_t(d.Hv) * d.Dv + 2u * d.Hv;
    GdnVerify v;
    v.qkv[0] = impl_->buffer(size_t(kVerifyRows) * C * 4);
    v.qkv[1] = impl_->buffer(size_t(kDecodeRows) * C * 4);
    v.tape[0] = impl_->buffer(size_t(kVerifyRows) * tape_row * 4);
    v.tape[1] = impl_->buffer(size_t(kDecodeRows) * tape_row * 4);
    v.cur = 0;
    return v;
}

KvCache Branches::new_kv_cache(uint32_t tokens) {
    const BranchDims& d = impl_->d;
    KvCache c;
    if (d.paged_kv) {
        c.buf_slab_table = impl_->buffer(sizeof(Q4KvSlabTableHost), true);
        std::memset([(id<MTLBuffer>)c.buf_slab_table contents], 0, sizeof(Q4KvSlabTableHost));
        c.cap = 0;
        if (impl_->has_qsa) {
            c.idx = impl_->qsa.new_state(0);
            c.idx.bkeys = c.buf_slab_table;
        }
        return c;
    }
    if (tokens == 0) tokens = d.kv_capacity;
    const size_t bytes = size_t(tokens) * d.Hkv * d.Dh * 2;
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
    if (d.paged_kv || tokens <= c.cap) return;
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
    qd.max_rows = d.max_rows;
    qd.bkeys_f16 = d.bkeys_f16;
    const size_t row_bytes = (d.kv_bits == 16u) ? (size_t(d.Dh) * 2u) : ((d.kv_bits == 8u) ? (size_t(d.Dh) + 16u) : (size_t(d.Dh) / 2u + 16u));
    return size_t(tokens) * d.Hkv * row_bytes * 2u + (d.qsa ? Qsa::state_bytes(qd, tokens) : 0u);
}

Qsa& Branches::qsa() { return impl_->qsa; }
const Qsa& Branches::qsa() const { return impl_->qsa; }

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
        [enc dispatchThreadgroups:MTLSizeMake(N / (I.g1_r * I.g1_nsg), 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * I.g1_nsg, 1, 1)];
        return;
    }
    if (M <= 8u) {   // qwen38.mm encode_qmm_q4_f16x, store epilogue, no split-K (every Qwen4 linear has K < 6144)
        if (M == 2u && (K & 63u) == 0u && (x_off & 15u) == 0u)
            dispatch(kgen::LIN2_ST, M, x_off, y_off, MTLSizeMake(ceil_div(N, 16u), 1, 1), MTLSizeMake(128, 1, 1));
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
                          id inject, GdnVerify* v, uint32_t flush_keep, GdnVerify* flush_v) {
    const Impl& I = *impl_;
    const BranchDims& d = I.d;
    if (M == 0 || M > d.max_rows) throw std::runtime_error("qwen4: encode_gdn row count " + std::to_string(M) + " outside 1.." +
                                                           std::to_string(d.max_rows));
    if (w.a.out != d.Hv || w.b.out != d.Hv || w.qkv.out != d.C() || w.z.out != d.Hv * d.Dv || w.out.out != d.D)
        throw std::runtime_error("qwen4: GatedDeltaNet weights do not match the configured shapes");
    if (h != nil && M > kDecodeRows) throw std::runtime_error("qwen4: encode_gdn fuses the inject only up to kDecodeRows rows");
    if (v != nullptr) {
        if (M > kVerifyRows) throw std::runtime_error("qwen4: a verify call takes at most " + std::to_string(kVerifyRows) + " rows");
        encode_gdn_verify(enc, w, s, x, y, M, *v, h, inject, flush_keep);
        return;
    }

    if (M <= kDecodeRows && ((M <= 2u && I.gdn_in != nil) || (M >= 3u && I.gdn_in_m8 != nil))) {
        // Fused 1..8 row GDN input projection (qkv + z + a + b in one dispatch), then fused core, then out_proj + inject.
        const uint32_t total_n = d.C() + d.Hv * d.Dv + 2u * d.Hv;
        if (M == 1u) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_in];
            bind_buffers(enc, {w.qkv.w, w.qkv.s, w.qkv.b, w.z.w, w.z.s, w.z.b, w.a.w, w.a.s, w.a.b, w.b.w, w.b.s, w.b.b,
                               x, I.qkv, I.z, I.a, I.b});
            [enc dispatchThreadgroups:MTLSizeMake(total_n / (I.g1_r * I.g1_nsg), 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * I.g1_nsg, 1, 1)];
        } else if (M == 2u) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_in_m2];
            bind_buffers(enc, {w.qkv.w, w.qkv.s, w.qkv.b, w.z.w, w.z.s, w.z.b, w.a.w, w.a.s, w.a.b, w.b.w, w.b.s, w.b.b,
                               x, I.qkv, I.z, I.a, I.b});
            [enc setBytes:&M length:sizeof(uint32_t) atIndex:17];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / (I.g1_r * I.g1_nsg), 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * I.g1_nsg, 1, 1)];
        } else {
            const QmmParams qp{M, total_n, d.D, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_in_m8];
            bind_buffers(enc, {w.qkv.w, w.qkv.s, w.qkv.b, w.z.w, w.z.s, w.z.b, w.a.w, w.a.s, w.a.b, w.b.w, w.b.s, w.b.b,
                               x, I.qkv, I.z, I.a, I.b});
            [enc setBytes:&qp length:sizeof(qp) atIndex:17];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / I.gdn_in_m8_bn, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        barrier(enc);
        const bool has_flush = (flush_keep > 0u && flush_v != nullptr);
        const Q4GdnCoreRtHost cp{1e-6f / float(d.Dk), d.eps, d.Dk, d.Dv, M, has_flush ? flush_keep : 0u, 2u, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_core];
        bind_buffers(enc, {I.qkv, w.conv_w, s.conv, s.conv_next, I.a, I.b, w.A_log, w.dt_bias, s.ssm, I.z, w.norm, I.gn});
        [enc setBytes:&cp length:sizeof(cp) atIndex:12];
        bind_buffers(enc, {s.ssm, has_flush ? flush_v->qkv[flush_v->cur] : I.dummy,
                           has_flush ? flush_v->tape[flush_v->cur] : I.dummy, I.dummy}, 13);
        [enc dispatchThreadgroups:MTLSizeMake(d.Hv, 1, 1) threadsPerThreadgroup:MTLSizeMake(I.gdn_core_tg, 1, 1)];
        std::swap(s.conv, s.conv_next);
        barrier(enc);
        encode_out(enc, w.out, I.gn, y, M, h, inject);
        return;
    }

    if (M > kDecodeRows && flush_keep > 0u && flush_v != nullptr) {
        encode_gdn_commit(enc, w, s, *flush_v, flush_keep, kVerifyRows);
        barrier(enc);
        flush_keep = 0u;
    }

    // Projections: qkv [M, C], z [M, Hv Dv] (float32). With the chunkwise recurrence, z runs alongside the recurrence over
    // the chunks (few threadgroups, one chunk after another) instead of here.
    const bool wy = M >= kWyMinRows;
    encode_linear(enc, w.qkv, x, 0, I.qkv, 0, M);
    if (!wy) encode_linear(enc, w.z, x, 0, I.z, 0, M);
    encode_gdn_core(enc, w, s, x, M, /*z_ready=*/!wy, flush_keep, flush_v);
    encode_out(enc, w.out, I.gn, y, M, h, inject);
}

// A speculative verify call: qkv goes to v.qkv[next_bank] and the compact recurrence tape (k_norm, v_silu, g, beta) goes
// to v.tape[next_bank]. When flush_keep > 0, the previous verify's accepted rows are replayed in registers from
// v.tape[prev_bank] into s.ssm and s.conv is advanced in O(1) before running the M new rows (no shadow ssm buffer).
void Branches::encode_gdn_verify(id<MTLComputeCommandEncoder> enc, const GdnWeights& w, GdnState& s, id x, id y, uint32_t M,
                                 GdnVerify& v, id h, id inject, uint32_t flush_keep) {
    const Impl& I = *impl_;
    const BranchDims& d = I.d;
    const uint32_t prev_bank = v.cur;
    const uint32_t next_bank = (M <= kDecodeRows) ? (v.cur ^ 1u) : 0u;
    if (flush_keep > 0u && next_bank == prev_bank) {
        encode_gdn_commit(enc, w, s, v, flush_keep, kVerifyRows);
        barrier(enc);
        flush_keep = 0u;
    }
    id qkv_dst = v.qkv[next_bank];
    if (M <= kDecodeRows && ((M <= 2u && I.gdn_in != nil) || (M >= 3u && I.gdn_in_m8 != nil))) {
        const uint32_t total_n = d.C() + d.Hv * d.Dv + 2u * d.Hv;
        if (M == 1u) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_in];
            bind_buffers(enc, {w.qkv.w, w.qkv.s, w.qkv.b, w.z.w, w.z.s, w.z.b, w.a.w, w.a.s, w.a.b, w.b.w, w.b.s, w.b.b,
                               x, qkv_dst, I.z, I.a, I.b});
            [enc dispatchThreadgroups:MTLSizeMake(total_n / (I.g1_r * I.g1_nsg), 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * I.g1_nsg, 1, 1)];
        } else if (M == 2u) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_in_m2];
            bind_buffers(enc, {w.qkv.w, w.qkv.s, w.qkv.b, w.z.w, w.z.s, w.z.b, w.a.w, w.a.s, w.a.b, w.b.w, w.b.s, w.b.b,
                               x, qkv_dst, I.z, I.a, I.b});
            [enc setBytes:&M length:sizeof(uint32_t) atIndex:17];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / (I.g1_r * I.g1_nsg), 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * I.g1_nsg, 1, 1)];
        } else {
            const QmmParams qp{M, total_n, d.D, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_in_m8];
            bind_buffers(enc, {w.qkv.w, w.qkv.s, w.qkv.b, w.z.w, w.z.s, w.z.b, w.a.w, w.a.s, w.a.b, w.b.w, w.b.s, w.b.b,
                               x, qkv_dst, I.z, I.a, I.b});
            [enc setBytes:&qp length:sizeof(qp) atIndex:17];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / I.gdn_in_m8_bn, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    } else {
        encode_linear(enc, w.qkv, x, 0, qkv_dst, 0, M);
        encode_linear(enc, w.z, x, 0, I.z, 0, M);
        {
            const QmmParams qp{M, d.Hv, d.D, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)(M <= 8u ? I.ab8 : I.ab16)];
            bind_buffers(enc, {w.a.w, w.a.s, w.a.b, w.b.w, w.b.s, w.b.b, x, I.a, I.b});
            [enc setBytes:&qp length:sizeof(qp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(2u * ceil_div(d.Hv, 8u), M <= 8u ? 1u : ceil_div(M, 16u), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }
    barrier(enc);
    const Q4GdnCoreRtHost cp{1e-6f / float(d.Dk), d.eps, d.Dk, d.Dv, M, flush_keep, 1u, 0u};
    if (M > kDecodeRows && I.gdn_core_512_p1 != nil && I.gdn_core_512_p2 != nil) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_core_512_p1];
        bind_buffers(enc, {qkv_dst, w.conv_w, s.conv, s.conv_next, I.a, I.b, w.A_log, w.dt_bias});
        [enc setBytes:&cp length:sizeof(cp) atIndex:8];
        bind_buffers(enc, {flush_keep > 0u ? v.qkv[prev_bank] : I.dummy, v.tape[next_bank], I.qkv}, 9);
        [enc dispatchThreadgroups:MTLSizeMake(d.Hv, 1, 1) threadsPerThreadgroup:MTLSizeMake(I.gdn_core_tg, 1, 1)];
        barrier(enc);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_core_512_p2];
        bind_buffers(enc, {s.ssm, I.z, w.norm, I.gn});
        [enc setBytes:&cp length:sizeof(cp) atIndex:4];
        bind_buffers(enc, {s.ssm, flush_keep > 0u ? v.tape[prev_bank] : I.dummy, v.tape[next_bank], I.qkv}, 5);
        [enc dispatchThreadgroups:MTLSizeMake(d.Hv, 1, 1) threadsPerThreadgroup:MTLSizeMake(I.gdn_core_tg, 1, 1)];
    } else {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_core];
        bind_buffers(enc, {qkv_dst, w.conv_w, s.conv, s.conv_next, I.a, I.b, w.A_log, w.dt_bias, s.ssm, I.z, w.norm, I.gn});
        [enc setBytes:&cp length:sizeof(cp) atIndex:12];
        bind_buffers(enc, {s.ssm, flush_keep > 0u ? v.qkv[prev_bank] : I.dummy,
                           flush_keep > 0u ? v.tape[prev_bank] : I.dummy, v.tape[next_bank]}, 13);
        [enc dispatchThreadgroups:MTLSizeMake(d.Hv, 1, 1) threadsPerThreadgroup:MTLSizeMake(I.gdn_core_tg, 1, 1)];
    }
    if (flush_keep > 0u) std::swap(s.conv, s.conv_next);
    v.cur = next_bank;
    barrier(enc);
    encode_out(enc, w.out, I.gn, y, M, h, inject);
}

void Branches::encode_gdn_commit(id<MTLComputeCommandEncoder> enc, const GdnWeights& w, GdnState& s, GdnVerify& v, uint32_t keep,
                                 uint32_t M) {
    const Impl& I = *impl_;
    const BranchDims& d = I.d;
    if (keep == 0 || keep > M || M > kVerifyRows) throw std::runtime_error("qwen4: encode_gdn_commit keep/M out of range");
    // Standalone tape flush: replay `keep` rows from v.tape[v.cur] into s.ssm and advance s.conv in O(1) (M = 0).
    const Q4GdnCoreRtHost cp{1e-6f / float(d.Dk), -1.0f, d.Dk, d.Dv, 0u, keep, 0u, 0u};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_core];
    bind_buffers(enc, {I.dummy, w.conv_w, s.conv, s.conv_next, I.dummy, I.dummy, w.A_log, w.dt_bias, s.ssm, I.dummy, w.norm, I.dummy});
    [enc setBytes:&cp length:sizeof(cp) atIndex:12];
    bind_buffers(enc, {s.ssm, v.qkv[v.cur], v.tape[v.cur], I.dummy}, 13);
    [enc dispatchThreadgroups:MTLSizeMake(d.Hv, 1, 1) threadsPerThreadgroup:MTLSizeMake(I.gdn_core_tg, 1, 1)];
    std::swap(s.conv, s.conv_next);
}

void Branches::encode_gdn_core(id<MTLComputeCommandEncoder> enc, const GdnWeights& w, GdnState& s, id x, uint32_t M, bool z_ready,
                               uint32_t flush_keep, GdnVerify* flush_v) {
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
        const bool has_flush = (flush_keep > 0u && flush_v != nullptr);
        const Q4GdnCoreRtHost cp{1e-6f / float(d.Dk), d.eps, d.Dk, d.Dv, M, has_flush ? flush_keep : 0u, 2u, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)I.gdn_core];
        bind_buffers(enc, {I.qkv, w.conv_w, s.conv, s.conv_next, I.a, I.b, w.A_log, w.dt_bias, s.ssm, I.z, w.norm, I.gn});
        [enc setBytes:&cp length:sizeof(cp) atIndex:12];
        bind_buffers(enc, {s.ssm, has_flush ? flush_v->qkv[flush_v->cur] : I.dummy,
                           has_flush ? flush_v->tape[flush_v->cur] : I.dummy, I.dummy}, 13);
        [enc dispatchThreadgroups:MTLSizeMake(d.Hv, 1, 1) threadsPerThreadgroup:MTLSizeMake(I.gdn_core_tg, 1, 1)];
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
    const Impl::OutInjSet* found = nullptr;
    for (const Impl::OutInjSet& s : I.out_inj)
        if (s.k == w.in) found = &s;
    if (found == nullptr || w.out != I.out_inj_n || M == 0 || M > kDecodeRows)
        throw std::runtime_error("qwen4: no fused output projection for this shape or row count");
    if (M == 1u) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)found->pso1];
        bind_buffers(enc, {w.w, w.s, w.b, x, y, h, inject});
        [enc dispatchThreadgroups:MTLSizeMake(w.out / (I.g1_r * I.g1_nsg), 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * I.g1_nsg, 1, 1)];
        return;
    }
    if (M >= 3u && found->pso_m8 != nil) {
        const QmmParams qp{M, w.out, w.in, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)found->pso_m8];
        bind_buffers(enc, {w.w, w.s, w.b, x, y, h, inject});
        [enc setBytes:&qp length:sizeof(qp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(w.out / found->m8_bn, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    const uint32_t bi = (M == 2u) ? 0u : (M == 3u ? 1u : 2u);
    const QmmParams qp{M, w.out, w.in, 0u};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)found->pso_m[bi]];
    bind_buffers(enc, {w.w, w.s, w.b, x, y, h, inject});
    [enc setBytes:&qp length:sizeof(qp) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(w.out / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

void Branches::encode_attn(id<MTLComputeCommandEncoder> enc, const AttnWeights& w, const KvCache& c, id x, id y, uint32_t M,
                           uint32_t pos, id h, id inject, id phys_pt) {
    const Impl& I = *impl_;
    const BranchDims& d = I.d;
    if (M == 0 || M > d.max_rows) throw std::runtime_error("qwen4: encode_attn row count " + std::to_string(M) + " outside 1.." +
                                                           std::to_string(d.max_rows));
    if (w.q.out != 2u * d.Hq * d.Dh || w.k.out != d.Hkv * d.Dh || w.v.out != d.Hkv * d.Dh || w.o.out != d.D)
        throw std::runtime_error("qwen4: attention weights do not match the configured shapes");
    if (h != nil && M > kDecodeRows) throw std::runtime_error("qwen4: encode_attn fuses the inject only up to kDecodeRows rows");
    id qp = I.qkv, kp = I.q, vp = I.k;   // aliases, see Impl and encode_attn_core
    const bool qsa = I.has_qsa && w.idx.proj.out != 0, sparse = qsa && I.qsa.sparse(pos, M);
    id kv0 = d.paged_kv ? c.buf_slab_table : c.k;
    id kv1 = d.paged_kv ? phys_pt : c.v;
    const bool can_fused_attn_m2 = (M <= 2u) && ((qsa && I.attn_in_dense != nil && I.attn_in_sparse != nil) || (!qsa && I.attn_in3 != nil));
    const bool can_fused_attn_m8 = (M >= 3u && M <= kDecodeRows) && ((qsa && I.attn_in_dense_m8 != nil && I.attn_in_sparse_m8 != nil) || (!qsa && I.attn_in3_m8 != nil));
    if (can_fused_attn_m2 || can_fused_attn_m8) {
        const Q4W& iw = qsa ? (sparse ? w.idx.proj : w.idx.proj_k) : w.v;
        const uint32_t total_n = w.q.out + w.k.out + w.v.out + (qsa ? iw.out : 0u);
        if (M == 1u) {
            id pso = qsa ? (sparse ? I.attn_in_sparse : I.attn_in_dense) : I.attn_in3;
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
            bind_buffers(enc, {w.q.w, w.q.s, w.q.b, w.k.w, w.k.s, w.k.b, w.v.w, w.v.s, w.v.b, iw.w, iw.s, iw.b,
                               x, qp, kp, vp, qsa ? I.qsa.proj() : I.dummy});
            [enc dispatchThreadgroups:MTLSizeMake(total_n / (I.g1_r * I.g1_nsg), 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * I.g1_nsg, 1, 1)];
        } else if (M == 2u) {
            id pso = qsa ? (sparse ? I.attn_in_sparse_m2 : I.attn_in_dense_m2) : I.attn_in3_m2;
            [enc setComputePipelineState:(id<MTLComputePipelineState>)pso];
            bind_buffers(enc, {w.q.w, w.q.s, w.q.b, w.k.w, w.k.s, w.k.b, w.v.w, w.v.s, w.v.b, iw.w, iw.s, iw.b,
                               x, qp, kp, vp, qsa ? I.qsa.proj() : I.dummy});
            [enc setBytes:&M length:sizeof(uint32_t) atIndex:17];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / (I.g1_r * I.g1_nsg), 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * I.g1_nsg, 1, 1)];
        } else if (qsa) {
            const QmmParams qpm{M, total_n, d.D, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)(sparse ? I.attn_in_sparse_m8 : I.attn_in_dense_m8)];
            bind_buffers(enc, {w.q.w, w.q.s, w.q.b, w.k.w, w.k.s, w.k.b, w.v.w, w.v.s, w.v.b, iw.w, iw.s, iw.b,
                               x, qp, kp, vp, I.qsa.proj()});
            [enc setBytes:&qpm length:sizeof(qpm) atIndex:17];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / I.attn_in_qsa_m8_bn, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            const QmmParams qpm{M, total_n, d.D, 0u};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.attn_in3_m8];
            bind_buffers(enc, {w.q.w, w.q.s, w.q.b, w.k.w, w.k.s, w.k.b, w.v.w, w.v.s, w.v.b, x, qp, kp, vp});
            [enc setBytes:&qpm length:sizeof(qpm) atIndex:13];
            [enc dispatchThreadgroups:MTLSizeMake(total_n / I.attn_in3_m8_bn, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        barrier(enc);
        // Core with Q/K/V and index_qk_proj already projected: single fused prep dispatch.
        const uint32_t kv_len = pos + M;
        const struct {
            uint32_t M, pos, rotary_dim, proj_stride, k_off, ring_mask, do_q, pad;
            float rope_theta, eps;
        } apr{M,
              pos,
              d.rotary_dim,
              qsa ? (sparse ? (d.qsa_dims.IH + 1u) * d.qsa_dims.ID : d.qsa_dims.ID) : 0u,
              qsa ? (sparse ? d.qsa_dims.IH * d.qsa_dims.ID : 0u) : 0u,
              qsa ? I.qsa.ring_mask() : 0u,
              sparse ? 1u : 0u,
              0u,
              d.rope_theta,
              d.eps};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)I.attn_prep];
        if (qsa) {
            bind_buffers(enc, {qp, kp, vp, w.q_norm, w.k_norm, I.yg, I.z, kv0, kv1, I.qsa.proj(), w.idx.q_ln, w.idx.k_ln,
                               I.qsa.q_buf(), c.idx.ring, d.paged_kv ? I.dummy : c.idx.bkeys});
        } else {
            bind_buffers(enc, {qp, kp, vp, w.q_norm, w.k_norm, I.yg, I.z, kv0, kv1, I.dummy, I.dummy, I.dummy,
                               I.dummy, I.dummy, I.dummy});
        }
        [enc setBytes:&apr length:sizeof(apr) atIndex:15];
        [enc dispatchThreadgroups:MTLSizeMake(d.Hq + d.Hkv + (qsa ? (d.qsa_dims.IH + 1u) : 0u), M, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        barrier(enc);
        if (sparse) {
            encode_attn_sparse(enc, c, M, pos, phys_pt);
        } else if (M >= 2u && kv_len >= 512u && M * kv_len >= 2560u) {
            // At medium/long dense context (kv_len >= 512, M * kv_len >= 2560), KV is SLC-resident and scalar FlashDecoding
            // becomes compute-bound; hardware simdgroup_half8x8 MMA (attn_2d) is 1.5x-2.3x faster.
            const uint32_t BQ = 24u;
            const uint32_t q_rows = M * (d.Hq / d.Hkv);
            const uint32_t splits = choose_splits(kv_len, M, d.Hq, d.Hkv, d.Dh, I.gpu_cores, I.bw_gbs, kMaxSplitSlots, BQ, d.kv_bits);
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
            up.use_page_table = d.paged_kv ? 1u : 0u;
            up.num_q_heads = d.Hq;
            up.num_kv_heads = d.Hkv;
            up.head_dim = d.Dh;
            up.flags = UATTN_FLAG_HAS_GATE | UATTN_FLAG_OUT_F16;
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.attn_2d];
            bind_buffers(enc, {I.yg, kv0, kv1, I.dummy, I.dummy, I.z, splits == 1u ? I.gn : I.split_o, splits == 1u ? I.dummy : I.split_lse});
            [enc setBytes:&up length:sizeof(up) atIndex:8];
            [enc setBuffer:(id<MTLBuffer>)I.dummy offset:0 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(ceil_div(q_rows, BQ), d.Hkv, splits) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
            if (splits > 1u) {
                barrier(enc);
                [enc setComputePipelineState:(id<MTLComputePipelineState>)I.combine];
                bind_buffers(enc, {I.split_o, I.split_lse, I.z, I.gn});
                [enc setBytes:&up length:sizeof(up) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(d.Hq, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            barrier(enc);
        } else {
            const bool m2_batched = (M == 2u && I.attn_dec_m2 != nil);
            const uint32_t grid_m = m2_batched ? 1u : M;
            uint32_t splits = 1u;
            if (kv_len > 64u) {
                const uint32_t target_tgs = 2u * I.gpu_cores;
                const uint32_t max_by_len = std::max(1u, ceil_div(kv_len, 16u));
                const uint32_t max_by_ws = std::max(1u, kMaxSplitSlots / std::max(1u, M * d.Hq));
                splits = std::min({ceil_div(target_tgs, std::max(1u, grid_m * d.Hkv)), max_by_len, max_by_ws, 64u});
                const uint32_t chunk = ((kv_len + splits - 1u) / splits + 7u) & ~7u;
                splits = std::max(1u, ceil_div(kv_len, chunk));
            }
            UnifiedAttnParams up{};
            up.Q_batch = M;
            up.kv_len = kv_len;
            up.q_start_pos = pos;
            up.num_splits = splits;
            up.scale_log2 = (1.0f / std::sqrt(float(d.Dh))) * 1.4426950408889634f;
            up.use_page_table = d.paged_kv ? 1u : 0u;
            up.num_q_heads = d.Hq;
            up.num_kv_heads = d.Hkv;
            up.head_dim = d.Dh;
            up.flags = UATTN_FLAG_HAS_GATE | UATTN_FLAG_OUT_F16;
            [enc setComputePipelineState:(id<MTLComputePipelineState>)(m2_batched ? I.attn_dec_m2 : I.attn_dec)];
            bind_buffers(enc, {I.yg, kv0, kv1, I.z, splits == 1u ? I.gn : I.split_o, splits == 1u ? I.dummy : I.split_lse});
            [enc setBytes:&up length:sizeof(up) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(d.Hkv, splits, grid_m) threadsPerThreadgroup:MTLSizeMake(32u * (d.Hq / d.Hkv), 1, 1)];
            if (splits > 1u) {
                barrier(enc);
                [enc setComputePipelineState:(id<MTLComputePipelineState>)I.combine];
                bind_buffers(enc, {I.split_o, I.split_lse, I.z, I.gn});
                [enc setBytes:&up length:sizeof(up) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(d.Hq, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            barrier(enc);
        }
        encode_out(enc, w.o, I.gn, y, M, h, inject);
        return;
    }
    encode_linear(enc, w.q, x, 0, qp, 0, M);
    encode_linear(enc, w.k, x, 0, kp, 0, M);
    encode_linear(enc, w.v, x, 0, vp, 0, M);
    encode_attn_core(enc, w, c, x, M, pos, /*proj_barrier=*/true, /*idx_ready=*/false, phys_pt);
    encode_out(enc, w.o, I.gn, y, M, h, inject);
}

// proj_barrier: the caller recorded the q/k/v projections without a barrier after them (this records the indexer projection
// next to them, then the barrier); else it put a barrier after them (the indexer projection gets its own).
void Branches::encode_attn_core(id<MTLComputeCommandEncoder> enc, const AttnWeights& w, const KvCache& c, id x, uint32_t M, uint32_t pos,
                                bool proj_barrier, bool idx_ready, id phys_pt) {
    Impl& I = *impl_;
    const BranchDims& d = I.d;
    if (M == 0 || M > d.max_rows) throw std::runtime_error("qwen4: encode_attn row count " + std::to_string(M) + " outside 1.." +
                                                           std::to_string(d.max_rows));
    if (!d.paged_kv && uint64_t(pos) + M > c.cap)
        throw std::runtime_error("qwen4: attention at positions " + std::to_string(pos) + ".." + std::to_string(pos + M - 1) +
                                 " is past the KV cache capacity of " + std::to_string(c.cap) + " tokens");
    id qp = I.qkv, kp = I.q, vp = I.k, aq = I.yg, gate = I.z, ao = I.gn;   // aliases, see Impl
    id kv0 = d.paged_kv ? c.buf_slab_table : c.k;
    id kv1 = d.paged_kv ? phys_pt : c.v;
    const uint32_t kv_len = pos + M;
    // QSA: the full index_qk_proj when this chunk selects, else only its key rows (the block keys are kept from the start).
    const bool qsa = I.has_qsa && w.idx.proj.out != 0, sparse = qsa && I.qsa.sparse(pos, M);
    if (qsa && !idx_ready) encode_linear(enc, sparse ? w.idx.proj : w.idx.proj_k, x, 0, I.qsa.proj(), 0, M);
    if (proj_barrier || (qsa && !idx_ready)) barrier(enc);

    if (M <= kDecodeRows) {
        const struct {
            uint32_t M, pos, rotary_dim, proj_stride, k_off, ring_mask, do_q, pad;
            float rope_theta, eps;
        } apr{M,
              pos,
              d.rotary_dim,
              qsa ? (sparse ? (d.qsa_dims.IH + 1u) * d.qsa_dims.ID : d.qsa_dims.ID) : 0u,
              qsa ? (sparse ? d.qsa_dims.IH * d.qsa_dims.ID : 0u) : 0u,
              qsa ? I.qsa.ring_mask() : 0u,
              sparse ? 1u : 0u,
              0u,
              d.rope_theta,
              d.eps};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)I.attn_prep];
        if (qsa) {
            bind_buffers(enc, {qp, kp, vp, w.q_norm, w.k_norm, aq, gate, kv0, kv1, I.qsa.proj(), w.idx.q_ln, w.idx.k_ln,
                               I.qsa.q_buf(), c.idx.ring, d.paged_kv ? I.dummy : c.idx.bkeys});
        } else {
            bind_buffers(enc, {qp, kp, vp, w.q_norm, w.k_norm, aq, gate, kv0, kv1, I.dummy, I.dummy, I.dummy,
                               I.dummy, I.dummy, I.dummy});
        }
        [enc setBytes:&apr length:sizeof(apr) atIndex:15];
        [enc dispatchThreadgroups:MTLSizeMake(d.Hq + d.Hkv + (qsa ? (d.qsa_dims.IH + 1u) : 0u), M, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    } else {
        const FullAttnParams fp{M,          d.Hq, d.Hkv, d.Dh, d.rotary_dim, pos, kv_len, d.rope_theta, d.eps,
                                1.0f / std::sqrt(float(d.Dh)), 1u, 0, 0u, 0u};
        // q_norm, RoPE on the first rotary_dim dims (NeoX pairs), gate split out: Q and gate float32 [M, Hq, Dh].
        [enc setComputePipelineState:(id<MTLComputePipelineState>)I.q_prep];
        bind_buffers(enc, {qp, w.q_norm, aq, gate});
        [enc setBytes:&fp length:sizeof(fp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(d.Hq, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        // k_norm and RoPE, then K and V into flat or paged KV slabs.
        [enc setComputePipelineState:(id<MTLComputePipelineState>)I.kv_prep];
        bind_buffers(enc, {kp, vp, w.k_norm});
        [enc setBytes:&fp length:sizeof(fp) atIndex:3];
        if (d.paged_kv) {
            [enc setBuffer:(id<MTLBuffer>)c.buf_slab_table offset:0 atIndex:8];
            [enc setBuffer:(id<MTLBuffer>)phys_pt offset:0 atIndex:9];
        } else {
            bind_buffers(enc, {c.k, c.v}, 4);
        }
        [enc dispatchThreadgroups:MTLSizeMake(d.Hkv, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        if (qsa) I.qsa.encode_prep(enc, w.idx, c.idx, M, pos, sparse, phys_pt);
    }
    barrier(enc);
    if (sparse) {
        encode_attn_sparse(enc, c, M, pos, phys_pt);
        return;
    }

    // Causal attention over kv_len keys, out * sigmoid(gate) as half [M, Hq Dh].
    const uint32_t BQ = 24u;
    if (M <= kDecodeRows && !(M >= 2u && kv_len >= 512u && M * kv_len >= 2560u)) {
        // Dedicated FP32-accumulating GQA FlashDecoding pass for short dense context (M == 2 batched over one KV pass).
        const bool m2_batched = (M == 2u && I.attn_dec_m2 != nil);
        const uint32_t grid_m = m2_batched ? 1u : M;
        uint32_t splits = 1u;
        if (kv_len > 64u) {
            const uint32_t target_tgs = 2u * I.gpu_cores;
            const uint32_t max_by_len = std::max(1u, ceil_div(kv_len, 16u));
            const uint32_t max_by_ws = std::max(1u, kMaxSplitSlots / std::max(1u, M * d.Hq));
            splits = std::min({ceil_div(target_tgs, std::max(1u, grid_m * d.Hkv)), max_by_len, max_by_ws, 64u});
            const uint32_t chunk = ((kv_len + splits - 1u) / splits + 7u) & ~7u;
            splits = std::max(1u, ceil_div(kv_len, chunk));
        }
        UnifiedAttnParams up{};
        up.Q_batch = M;
        up.kv_len = kv_len;
        up.q_start_pos = pos;
        up.num_splits = splits;
        up.scale_log2 = (1.0f / std::sqrt(float(d.Dh))) * 1.4426950408889634f;
        up.use_page_table = d.paged_kv ? 1u : 0u;
        up.num_q_heads = d.Hq;
        up.num_kv_heads = d.Hkv;
        up.head_dim = d.Dh;
        up.flags = UATTN_FLAG_HAS_GATE | UATTN_FLAG_OUT_F16;
        [enc setComputePipelineState:(id<MTLComputePipelineState>)(m2_batched ? I.attn_dec_m2 : I.attn_dec)];
        bind_buffers(enc, {aq, kv0, kv1, gate, splits == 1u ? ao : I.split_o, splits == 1u ? I.dummy : I.split_lse});
        [enc setBytes:&up length:sizeof(up) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(d.Hkv, splits, grid_m) threadsPerThreadgroup:MTLSizeMake(32u * (d.Hq / d.Hkv), 1, 1)];
        if (splits > 1u) {
            barrier(enc);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)I.combine];
            bind_buffers(enc, {I.split_o, I.split_lse, gate, ao});
            [enc setBytes:&up length:sizeof(up) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(d.Hq, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        barrier(enc);
        return;
    }
    const uint32_t q_rows = M * (d.Hq / d.Hkv);
    const uint32_t splits = choose_splits(kv_len, M, d.Hq, d.Hkv, d.Dh, I.gpu_cores, I.bw_gbs, kMaxSplitSlots, BQ, d.kv_bits);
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
    up.use_page_table = d.paged_kv ? 1u : 0u;
    up.num_q_heads = d.Hq;
    up.num_kv_heads = d.Hkv;
    up.head_dim = d.Dh;
    up.flags = UATTN_FLAG_HAS_GATE | UATTN_FLAG_OUT_F16;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)I.attn_2d];
    bind_buffers(enc, {aq, kv0, kv1, I.dummy, I.dummy, gate, splits == 1u ? ao : I.split_o, splits == 1u ? I.dummy : I.split_lse});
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

void Branches::encode_kv_copy_page(id<MTLComputeCommandEncoder> enc, const KvCache& c, uint32_t src_entry, uint32_t dst_entry,
                                   uint32_t num_tokens, bool copy_bkeys) {
    const Impl& I = *impl_;
    if (I.kv_copy_page == nil || num_tokens == 0u) return;
    const struct { uint32_t src_entry, dst_entry, num_tokens, copy_bkeys; } cp{
        src_entry, dst_entry, num_tokens, copy_bkeys ? 1u : 0u};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)I.kv_copy_page];
    [enc setBuffer:(id<MTLBuffer>)c.buf_slab_table offset:0 atIndex:0];
    [enc setBytes:&cp length:sizeof(cp) atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(I.d.Hkv, num_tokens, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

void Branches::encode_kv_paged_transfer(id<MTLComputeCommandEncoder> enc, const KvCache& c, id phys_pt, id flat_buf, size_t k_off,
                                        size_t v_off, size_t ks_off, size_t vs_off, size_t bk_off, uint32_t start_tok,
                                        uint32_t num_tokens, bool load, bool has_bkeys) {
    const Impl& I = *impl_;
    if (I.kv_paged_transfer == nil || num_tokens == 0u) return;
    const struct { uint32_t start_tok, num_tokens, dir, has_bkeys; } tp{
        start_tok, num_tokens, load ? 1u : 0u, has_bkeys ? 1u : 0u};
    const bool has_sb = I.d.kv_bits < 16u;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)I.kv_paged_transfer];
    bind_buffers(enc, {c.buf_slab_table, phys_pt, {flat_buf, k_off}, {flat_buf, v_off}});
    [enc setBuffer:(id<MTLBuffer>)(has_sb ? flat_buf : I.dummy) offset:(has_sb ? ks_off : 0u) atIndex:4];
    [enc setBuffer:(id<MTLBuffer>)(has_sb ? flat_buf : I.dummy) offset:(has_sb ? vs_off : 0u) atIndex:5];
    [enc setBuffer:(id<MTLBuffer>)(has_bkeys ? flat_buf : I.dummy) offset:(has_bkeys ? bk_off : 0u) atIndex:6];
    [enc setBytes:&tp length:sizeof(tp) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(I.d.Hkv, num_tokens, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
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
    struct { uint32_t R, C, ss, ds; } const rt{R, C, ss, ds};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)(to_float ? impl_->tr_h2f : impl_->tr_h2h)];
    bind_buffers(enc, {{src, src_off}, {dst, dst_off}});
    [enc setBytes:&rt length:sizeof(rt) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(ceil_div(C, 32u), ceil_div(R, 32u), 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
}

void Branches::encode_attn_sparse(id<MTLComputeCommandEncoder> enc, const KvCache& c, uint32_t M, uint32_t pos, id phys_pt) {
    Impl& I = *impl_;
    const BranchDims& d = I.d;
    id aq = I.yg, gate = I.z, ao = I.gn;   // as in encode_attn
    I.qsa.encode_select(enc, c.idx, M, pos, 3, phys_pt);
    barrier(enc);
    // Each token reads at most topk + 1 blocks; one threadgroup per (token, KV head) and split.
    const QsaDims& qd = I.qsa.dims();
    const uint32_t splits = choose_splits((qd.topk + 1u) * qd.compress, M, d.Hq, d.Hkv, d.Dh, I.gpu_cores, I.bw_gbs, kMaxSplitSlots,
                                          d.Hq / d.Hkv, d.kv_bits);
    id kv0 = d.paged_kv ? c.buf_slab_table : c.k;
    id kv1 = d.paged_kv ? phys_pt : c.v;
    I.qsa.encode_attn(enc, aq, kv0, kv1, gate, splits == 1u ? ao : I.split_o, splits == 1u ? I.dummy : I.split_lse, M, pos, splits);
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
                                  id argmax_out, size_t logits_off, size_t argmax_off, bool skip_logits) {
    const Impl& I = *impl_;
    if (I.head_max == nil || head.out != I.head_n || head.in != I.head_k)
        throw std::runtime_error("qwen4: the LM head kernels were not generated for this weight");
    const uint32_t n_tg = ceil_div(head.out, 8u);
    const QmmParams qp{1u, head.out, head.in, skip_logits ? 1u : 0u};   // add_residual=1 skips writing [V] shared logits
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

void Branches::encode_head_argmax_rows(id<MTLComputeCommandEncoder> enc, const Q4W& head, id x, id logits, id argmax_out,
                                       uint32_t M, bool write_logits) {
    encode_head_argmax_rows_at(enc, head, x, 0, logits, 0, argmax_out, 0, M, write_logits);
}

void Branches::encode_head_argmax_rows_at(id<MTLComputeCommandEncoder> enc, const Q4W& head, id x, size_t x_off, id logits,
                                          size_t logits_off, id argmax_out, size_t argmax_off, uint32_t M, bool write_logits) {
    if (M == 0 || M > kVerifyRows) throw std::runtime_error("qwen4: encode_head_argmax_rows takes 1.." + std::to_string(kVerifyRows) + " rows");
    const size_t D = impl_->head_k, V = impl_->head_n;
    const uint32_t step = (impl_->head_mma8 != nil) ? 8u : 16u;
    for (uint32_t m0 = 0; m0 < M; m0 += step)
        impl_->head_rows_impl(enc, head, x, x_off + size_t(m0) * D * 2u, logits, logits_off + size_t(m0) * V * 4u, argmax_out,
                              argmax_off + size_t(m0) * 4u, std::min(step, M - m0), m0, write_logits);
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
    explicit Impl(MetalContext& c) : ctx(c) {
        mem_shedder_id = MemoryGovernor::instance().register_shedder([this](MemoryPressureLevel lvl) -> size_t {
            const uint8_t v = static_cast<uint8_t>(lvl);
            uint8_t prev = pending_pressure_shed.load(std::memory_order_relaxed);
            while (v > prev && !pending_pressure_shed.compare_exchange_weak(prev, v, std::memory_order_release)) {}
            return 0u;
        });
    }
    ~Impl() {
        if (mem_shedder_id != 0) {
            MemoryGovernor::instance().unregister_shedder(mem_shedder_id);
            mem_shedder_id = 0;
        }
        wait_pending_save();
        for (auto& s : ram_snapshots) {
            if (s.save_cb != nil) {
                [(id<MTLCommandBuffer>)s.save_cb waitUntilCompleted];
                s.save_cb = nil;
            }
            mi::state_bank::discard_and_release_buffer(s.state_buf);
            kv_pool.release_pages(s.page_slots);
            mtp_pool.release_pages(s.mtp_page_slots);
        }
        ram_snapshots.clear();
        kv_pool.release_pages(active_kv_pages);
        mtp_pool.release_pages(mtp_kv_pages);
        if (ctx.supports_residency_set()) {
            std::vector<id> all_dead;
            all_dead.reserve(res_allocs.size() + resident_slab_bufs.size());
            all_dead.insert(all_dead.end(), res_allocs.begin(), res_allocs.end());
            all_dead.insert(all_dead.end(), resident_slab_bufs.begin(), resident_slab_bufs.end());
            if (!all_dead.empty()) ctx.remove_resident_allocations(all_dead, /*commit_now=*/true);
        }
    }
    MetalContext& ctx;
    std::vector<id> res_allocs;           // non-slab buffers registered in ctx.residency_set()
    std::vector<id> resident_slab_bufs;   // paged KV/bkeys slab buffers registered in ctx.residency_set()
    void register_resident(std::initializer_list<id> bufs) {
        if (!ctx.supports_residency_set()) return;
        std::vector<id> add;
        for (id b : bufs)
            if (b != nil) {
                add.push_back(b);
                res_allocs.push_back(b);
            }
        if (!add.empty()) ctx.add_resident_allocations(add, /*commit_now=*/false);
    }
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
    struct ExecStep {
        size_t layer_idx = 0;
        int state = -1;
        int pass = 0;
        bool save_anchor = false;
        bool workspace_entry = false;
        bool cross_mixer = false;
        bool save_s0 = false;
        bool save_sprev = false;
        bool apply_loop_cd = false;
        bool is_final_pass = true;
    };
    std::vector<ExecStep> exec_steps;
    q4m::LoopAdapter loop;
    id h_anchor = nil, h_sprev = nil, h_s0 = nil;
    id h_anchor1 = nil, h_sprev1 = nil, h_s01 = nil;
    id h_anchor2 = nil, h_sprev2 = nil, h_s02 = nil;
    bool loop_ple_in_core = false;
    bool loop_on() const { return loop.active(); }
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

    // Paged COW RadixKvPool (main attention layers + independent 1-layer pool for MTP).
    RadixKvPool kv_pool, mtp_pool;
    std::vector<uint32_t> active_kv_pages, synced_kv_pt;
    std::vector<uint32_t> mtp_kv_pages, synced_mtp_pt;
    id buf_kv_pt = nil, buf_mtp_pt = nil;
    bool mtp_has_qsa = false;

    // 6-slot RAM COW snapshot ring.
    static constexpr size_t MAX_RAM_SNAPSHOTS = 6u;
    struct RamSnapshot {
        std::vector<int> tokens;
        int position = 0;
        std::vector<uint32_t> page_slots;
        std::vector<uint32_t> mtp_page_slots;
        id state_buf = nil;          // GPU private: GDN conv+ssm, PLE conv_state, MTP hlast+hpend
        id save_cb = nil;            // async blit CB
        std::vector<float> qsa_ring_tails;   // min(pos, CR) rows per attn layer (+ MTP)
        std::vector<std::vector<int64_t>> ple_hist;
        std::vector<uint8_t> ple_valid;
        bool mtp_on = false;
        int mtp_pend = 0, mtp_guess = -1, mtp_d1 = -1;
        float mtp_c1 = 1.0f;
        uint64_t mtp_n_seen = 0, mtp_n_high = 0;
        bool df_on = false;
        int df_kv_len = 0, df_ring_valid_from = 0;
        uint64_t df_n_seen = 0, df_n_high = 0;
        int pin_priority = 0;
        uint64_t last_used_seq = 0;
        bool valid = false;
    };
    std::vector<RamSnapshot> ram_snapshots;
    uint64_t ram_snap_seq = 0;
    uint64_t mem_shedder_id = 0;
    std::atomic<uint8_t> pending_pressure_shed{0};

    void service_snapshot_pressure_and_volatility() {
        for (auto& s : ram_snapshots) {
            if (!s.valid || s.state_buf == nil) continue;
            if (s.save_cb != nil) {
                id<MTLCommandBuffer> scb = (id<MTLCommandBuffer>)s.save_cb;
                if (scb.status < MTLCommandBufferStatusCompleted) continue;
                const bool ok = (scb.error == nil && scb.status == MTLCommandBufferStatusCompleted);
                s.save_cb = nil;
                if (!ok) {
                    mi::state_bank::discard_and_release_buffer(s.state_buf);
                    kv_pool.release_pages(s.page_slots);
                    mtp_pool.release_pages(s.mtp_page_slots);
                    s.valid = false;
                    continue;
                }
            }
            mi::state_bank::mark_buffer_volatile(s.state_buf);
        }
        const uint8_t lvl = pending_pressure_shed.exchange(0u, std::memory_order_acq_rel);
        if (lvl >= static_cast<uint8_t>(MemoryPressureLevel::CRITICAL)) {
            for (auto& s : ram_snapshots) {
                if (!s.valid || s.pin_priority >= 2) continue;
                if (s.save_cb != nil) {
                    [(id<MTLCommandBuffer>)s.save_cb waitUntilCompleted];
                    s.save_cb = nil;
                }
                mi::state_bank::discard_and_release_buffer(s.state_buf);
                kv_pool.release_pages(s.page_slots);
                mtp_pool.release_pages(s.mtp_page_slots);
                s.valid = false;
            }
        }
    }

    // Async MICACHE3 disk writer state.
    std::thread save_thread;
    std::atomic<bool> save_in_flight{false};
    std::atomic<uint64_t> save_tmp_seq{0};
    void wait_pending_save() {
        if (save_thread.joinable()) save_thread.join();
        save_in_flight.store(false, std::memory_order_release);
    }

    // Keep-warm ANE throttle and prefill cancellation.
    std::chrono::steady_clock::time_point last_ane_warm{};
    bool has_ane_warm = false;
    std::function<bool()> prefill_cancel_fn;
    bool prefill_cancelled = false;
    bool skip_logits_next = false;

    // Suffix cache (prompt-lookup & repo-indexed speculative drafting).
    SuffixCache suffix;
    bool pld_enabled = true;
    std::vector<int> token_history;
    int32_t suffix_cursor = -1;
    bool suffix_from_sess = true;
    int suffix_streak = 0;
    int suffix_stale_steps = 0;
    uint64_t suffix_compact_epoch = 0;
    void push_history(const int* toks, size_t n, bool reset_cursor) {
        if (toks == nullptr || n == 0) return;
        token_history.insert(token_history.end(), toks, toks + n);
        suffix.push_session_tokens(toks, n);
        if (reset_cursor) {
            suffix_cursor = -1;
            suffix_from_sess = true;
            suffix_streak = 0;
            suffix_stale_steps = 0;
            df.suffix_pos = 0;
            df.suffix_len = 0;
            df.suffix_expect_anchor = -1;
        }
        if (suffix.compact_epoch() != suffix_compact_epoch) {
            suffix_compact_epoch = suffix.compact_epoch();
            if (suffix_from_sess) suffix_cursor = -1;
        }
    }

    // ANE prefill (Qwen4AneConfig): the packs, and the activations of the second and third chunks in flight (the first
    // uses e, h, x, y, inject above).
    std::unique_ptr<q4m::AneProj> ane;
    int ane_min = 640;
    id e1 = nil, h1 = nil, x1 = nil, y1 = nil, inject1 = nil;
    id e2 = nil, h2 = nil, x2 = nil, y2 = nil, inject2 = nil;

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
    enum { kProfCommit = 0, kProfTile, kProfPle, kProfLoop, kProfMix, kProfGdn, kProfAttn, kProfInject, kProfMoe, kProfHead, kProfMtp, kProfCount };
    bool prof_on = false;
    bool prof_verify = false;
    double prof_ms[kProfCount] = {};

    // Multi-token prediction (speculative decoding). The MTP head (SGLang Qwen4ExpForCausalLMMTP) runs one attention
    // decoder layer with its own KV cache on rows (main-model streams h after the last layer at position p, token p + 1)
    // at RoPE position p: x = fc_embedding(RMSNorm(embed(token))), h0[s] = x + fc_hidden(RMSNorm_{HC D}(h)[s]), then the
    // layer, its own final mixer and the target's lm_head (argmax: the draft for token p + 2). Further drafts chain one
    // row on the head's own output streams (the row before its final mixer) and the previous draft.
    //
    // Every main-model call that ends in an argmax (the last prefill chunk, a one-token step, a verify) also runs the
    // MTP layer on its rows in the same command buffer, the row whose next token is that argmax taking it from the GPU
    // (a verify: every row, with its own argmax), then the head on the row of the last emitted token: the first draft
    // of the next round is ready when the call returns. If the next input token is not that argmax (a sampled token,
    // a new user turn), that row runs again with the real token (pend == 1 or guess mismatch).
    struct Mtp {
        bool on = false;
        int depth = 1;            // draft tokens per round (at most)
        int max_spec = 0;         // set_max_spec_tokens
        // Drafting stops at the first draft whose cumulative probability (the product of draft_conf() over the drafts
        // so far) is below tau; below it on the first draft, the round is a one-token step. A verify row costs about a
        // fifth of a one-token step here (verify rows pick different experts), so unlikely drafts do not pay.
        // MOMETAL_QWEN4_MTP_TAU overrides (0: always draft `depth` tokens).
        float tau = 0.4f;
        // Depth 2: the second draft is made only when the first one's probability is at least tau2, and then always
        // verified. Its MTP step then runs on the GPU while the CPU records the verify call, whose last token (the
        // draft's embedding, its PLE n-gram rows, its dtok entry) is filled in once the step is done, just before the
        // commit. MOMETAL_QWEN4_MTP_TAU2 overrides (0 with tau 0).
        float tau2 = 0.7f;
        id chain_cb = nil;        // a draft step committed without waiting (run_mtp_step, wait = false)
        SafetensorsStore store, estore;   // the MTP tensors; model.embed_tokens (GPU embedding gather)
        q4m::Q4W fc_e, fc_h, emb;
        TensorView w_e, w_h;      // pre_fc_norm_embedding [D], pre_fc_norm_hidden [HC D] (bf16, 1 + w)
        q4m::HcWeights attn_hc, mlp_hc, final_hc;
        q4m::AttnWeights at;
        q4m::MoeWeights moe;
        q4m::KvCache kv;
        id rms_e = nil, rms_h = nil, fuse = nil, p_embed = nil, p_pick = nil;
        // e float [2 R, D] (shared; embeddings, CPU- or GPU-filled), ne half [R, D], fe float [R, D], nh half [R, HC D],
        // fh float [R HC, D], h float [R, HC, D] (the layer's streams), hin float [R, HC, D] (input hidden rows),
        // hlast float [HC, D] (the streams the next draft chains on), hpend float [HC, D] (main-model streams of position
        // pos - 1), logits float [V], argmax uint (shared: the draft), dtok uint [kVerifyRows] (shared: a verify's
        // drafts), nacc uint (shared: the accepted count of the last verify, as the GPU found it).
        id e = nil, ne = nil, fe = nil, nh = nil, fh = nil, h = nil, hin = nil, hlast = nil, hpend = nil, logits = nil,
           argmax = nil, dtok = nil, nacc = nil;
        // The MTP row of position pos - 1 (streams in hpend): 0 none (pos 0), 1 not run yet (its next token is the next
        // input token), 2 run with next token `guess`, which gave the draft `d1` and the chain streams in hlast.
        int pend = 0, guess = -1, d1 = -1;
        float c1 = 1.0f;          // draft_conf() of d1
        // A verify call waiting for its commit (recorded at the start of the next command buffer): keep of vM rows.
        bool commit = false;
        uint32_t keep = 0, vM = 0;
        std::vector<q4m::GdnVerify> gv;   // per recurrent layer
        static constexpr uint32_t kMaxVerifyCands = 4096u;
        id vlogits = nil, vargmax = nil;  // verify: logits float [kVerifyRows, V] (GPU-private), argmax uint [kVerifyRows] (shared)
        id vcands = nil, vcnt = nil;      // verify sampled candidate compaction: LogitCand [kVerifyRows, kMaxVerifyCands], uint [kVerifyRows]
        id p_vc_clear = nil, p_vc_scan = nil;
        // Draft head on one row of x: BitScreen (kgen_head: sign bits of the first bs_vocab lm_head rows, a popcount
        // screen against 3 bitplanes of x, up to 256 candidates rescored with the Q4 weights, the argmax of those), or
        // the full Q4 LM head (MOMETAL_QWEN4_MTP_HEAD=q4). The draft is a proposal only: the verify decides.
        // A second table over the first bs_small rows (98304 by default; MOMETAL_QWEN4_MTP_BS_VOCAB=n, n rounded down to
        // 2048, n >= the vocabulary turns it off) screens 40% of the bytes. It serves while at most 1/64 of the token ids
        // the model has been given since reset() (those below bs_vocab: the special tokens past it never count) are at
        // or past bs_small, else the full table: code and English text stay in the small one, other scripts switch to the
        // full one. A draft is a proposal only, so the choice changes speed, never the output.
        bool bs = false;
        uint32_t bs_vocab = 0, bs_extra = 0;   // screened rows (a multiple of 2048); extra candidate ids (EOS)
        uint32_t bs_small = 0, bs_extra_small = 0;   // rows of the small table (0: none); its extra ids
        uint64_t n_seen = 0, n_high = 0;   // context token ids below bs_vocab since reset(), and of those at or past bs_small
        void note(const int* t, size_t n) {
            for (size_t i = 0; i < n; ++i)
                if (t[i] >= 0 && static_cast<uint32_t>(t[i]) < bs_vocab) {
                    ++n_seen;
                    n_high += static_cast<uint32_t>(t[i]) >= bs_small;
                }
        }
        bool use_small() const { return bs_small != 0 && n_high * 64u <= n_seen; }
        // bs_ex: the EOS ids past bs_small (or bs_vocab), largest first: the first bs_extra of them are past bs_vocab.
        id bs_w = nil, bs_meta = nil, bs_xbp = nil, bs_xpc = nil, bs_top2 = nil, bs_cands = nil, bs_cnt = nil, bs_ex = nil,
           bs_y = nil, bs_parts = nil, bs_w_small = nil, bs_meta_small = nil;
        id p_quant = nil, p_score = nil, p_select = nil, p_rescore = nil, p_argmax = nil;
    } mtp;

    // DFlash 2 block-diffusion speculative drafter (replaces MTP when loaded).
    struct Df {
        static constexpr uint32_t kMaxSplitSlots = 8192u;
        static constexpr uint32_t kCtxChunk = 256u;
        bool on = false;
        std::unique_ptr<DFlashEngine> engine;
        uint32_t sel_top_k = 16u, fc_sk = 2u, down_sk = 2u, cap_rows = 0u;
        int kv_len = 0, ring_valid_from = 0, pending_commit = 0, pending_pos = 0, prefill_keep_from = 0;
        std::vector<id> k_cache, v_cache;
        id buf_capture = nil, buf_h = nil, buf_x = nil, buf_x2 = nil, buf_dyn = nil, buf_o = nil;
        id buf_q = nil, buf_k = nil, buf_v = nil, buf_q_h = nil, buf_kn = nil, buf_vn = nil, buf_attn_out = nil;
        id buf_split_o = nil, buf_split_lse = nil, buf_mlp_mid = nil, buf_sk_part = nil;
        id buf_topk_part = nil, buf_topk_out = nil, buf_sel_h = nil, buf_draft_ids = nil, buf_draft_dists = nil, buf_dummy = nil;
        id buf_seen_mask = nil;
        std::vector<int> seen_mask_set;
        uint64_t seen_mask_sampler_id = 0, seen_mask_epoch = 0;
        size_t seen_mask_synced_n = 0;
        int suffix_buf[SuffixBranch::MAX_CONT] = {};
        int suffix_pos = 0, suffix_len = 0, suffix_expect_anchor = -1;
        uint32_t small_vocab = 0u, small_rows = 0u, normal_vocab = 0u;
        uint64_t n_seen = 0, n_high = 0;
        id buf_row_map = nil;
        bool bs = false;
        int bs_mode = 1;   // 0 = q4, 1 = auto (exact Q4 for small_vocab, BitScreen for full vocab), 2 = always BitScreen
        uint32_t bs_vocab = 0u, bs_extra = 0u, bs_small = 0u, bs_extra_small = 0u;
        id bs_w = nil, bs_meta = nil, bs_w_small = nil, bs_meta_small = nil;
        id bs_xbp = nil, bs_xpc = nil, bs_top2 = nil, bs_cands = nil, bs_cnt = nil, bs_ex = nil, bs_y = nil, bs_parts = nil;
        id p_bs_quant = nil, p_bs_score = nil, p_bs_select = nil, p_bs_rescore = nil, p_bs_topk = nil;
        void note(const int* t, size_t n) {
            const uint32_t lim = (bs && bs_mode == 2) ? bs_vocab : normal_vocab;
            const uint32_t thr = (bs && bs_mode == 2) ? bs_small : small_vocab;
            if (thr == 0u) return;
            for (size_t i = 0; i < n; ++i)
                if (t[i] >= 0 && static_cast<uint32_t>(t[i]) < lim) {
                    ++n_seen;
                    n_high += static_cast<uint32_t>(t[i]) >= thr;
                }
        }
        bool use_small() const { return small_vocab != 0u && small_rows != 0u && buf_row_map != nil && n_high * 64u <= n_seen; }
        bool use_bs_small() const { return bs && bs_small != 0u && bs_w_small != nil && n_high * 64u <= n_seen; }
        __strong id pso_df[kgen::DF_COUNT] = {};
        __strong id pso_dfr[kgen::DFR_COUNT] = {};
        id pso_cap_f16 = nil, pso_sw8 = nil;
        __strong id pso_fc[kgen::LIN_COUNT] = {};
        __strong id pso_dn[kgen::LIN_COUNT] = {};
        __strong id pso_kv[kgen::LIN_COUNT] = {};
        id pso_kp_conv = nil, pso_qkv_fused = nil, pso_kv_fused = nil, pso_oproj = nil, pso_lmh_q4 = nil;

        mi::spec::DynHorizon dyn;
        float last_confs[8] = {};
        bool last_have_confs = false;
    } df;

    // Runtime exact-FP32 rank-R output projection (e.g. OpenUncensored edit.safetensors).
    struct ProjEdit {
        bool on = false;
        uint32_t rank = 0;
        uint32_t n_slots = 0;
        uint32_t n_br_layers = 0, n_mlp_layers = 0;
        uint64_t fingerprint = 0;
        float min_s = 0.0f, max_s = 0.0f;
        id buf_b = nil, pso = nil;
        std::vector<int32_t> br_slot, mlp_slot;
        std::vector<float> br_s, mlp_s;
        bool has_branch(size_t li) const { return on && li < br_slot.size() && br_slot[li] >= 0 && br_s[li] != 0.0f; }
        bool has_moe(size_t li) const { return on && li < mlp_slot.size() && mlp_slot[li] >= 0 && mlp_s[li] != 0.0f; }
    } edit;
    void load_edit(id<MTLDevice> dev, const q4m::EditOptions& opt, int n_layers);
    void encode_edit(id<MTLComputeCommandEncoder> enc, int32_t slot, float scale, id y_buf, id h_buf, id inj_buf, uint32_t M) const;

    void load_dflash(const std::string& model_dir, const std::string& dflash_dir);
    void init_dflash_runtime(id<MTLDevice> dev, int n_gdn, int vocab);
    void init_verify_compact(id<MTLDevice> dev);
    const float* read_private_vlogits_row(uint32_t row) const {
        if (mtp.vlogits == nil || logits == nil) return nullptr;
        const size_t row_bytes = size_t(info.vocab_size) * sizeof(float);
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromBuffer:(id<MTLBuffer>)mtp.vlogits sourceOffset:size_t(row) * row_bytes
                        toBuffer:(id<MTLBuffer>)logits destinationOffset:0 size:row_bytes];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error || cb.status != MTLCommandBufferStatusCompleted) return nullptr;
        }
        return static_cast<const float*>([(id<MTLBuffer>)logits contents]);
    }
    const float* read_private_vlogits_tmp(uint32_t n_rows, __strong id& tmp_out) const {
        if (mtp.vlogits == nil || n_rows == 0u) return nullptr;
        const size_t bytes = size_t(n_rows) * size_t(info.vocab_size) * sizeof(float);
        tmp_out = ctx.alloc_shared(bytes);
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromBuffer:(id<MTLBuffer>)mtp.vlogits sourceOffset:0 toBuffer:(id<MTLBuffer>)tmp_out destinationOffset:0 size:bytes];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error || cb.status != MTLCommandBufferStatusCompleted) { tmp_out = nil; return nullptr; }
        }
        return static_cast<const float*>([(id<MTLBuffer>)tmp_out contents]);
    }
    void encode_df_capture(id<MTLComputeCommandEncoder> enc, id src_f16, uint32_t src_row_off, uint32_t dst_row_off,
                           uint32_t n_rows, uint32_t slot_idx) const;
    void encode_df_linear(id<MTLComputeCommandEncoder> enc, const DFlashQ4Weight& w, const __strong id* pso_set,
                          id x_buf, size_t x_off, id y_buf, size_t y_off, uint32_t M) const;
    void encode_df_context_commit(id<MTLComputeCommandEncoder> enc, uint32_t cap_row_off, uint32_t n_rows,
                                  uint32_t pos_start) const;
    void flush_df_pending_commit();
    void sync_df_seen_mask(const Sampler* sampler);
    void encode_df_draft_step(id<MTLComputeCommandEncoder> enc, int start_pos, int anchor_token, Sampler* sampler);

    // verify: a speculative verify call (see run_chunk). before_commit: called after the first command buffer is
    // recorded and before its commit (the CPU-side inputs it reads may still be changed then).
    void run_chunk(const int* tokens, uint32_t M, bool last, double* gpu_ms, bool verify = false,
                   const std::function<void()>& before_commit = nullptr, bool write_vlogits = true,
                   float compact_margin = 0.0f, float compact_rp = 1.0f);
    double enc_ms = 0.0;   // CPU time of the last run_chunk up to its last commit (MOMETAL_QWEN4_MTP_TRACE)
    bool alloc_kv_slab(uint32_t slab_idx, uint32_t num_pages, bool is_mtp);
    void trim_empty_kv_slabs(uint32_t min_keep_slabs, bool is_mtp);
    void sync_page_table_gpu(bool is_mtp, size_t dirty_from = 0);
    bool evict_lru_ram_snapshot_for_kv(bool is_mtp);
    void prepare_kv_write(int start_pos, int n_tokens, bool is_mtp);
    void use_kv_slab_resources(id enc_id, const q4m::KvCache& c, uint32_t num_slabs, bool write) const;
    void flush_pending_commit();
    void update_kv_cache_bytes();
    void copy_ring_tails_out(uint32_t n_pos, std::vector<float>& out) const;
    void copy_ring_tails_in(uint32_t n_pos, const float* src);
    void rebuild_suffix_from_history();
    // Two chunks of MA and MB tokens with input and shared-expert projections on the ANE (see run_pair's comment).
    void run_pair(const int* tokens, uint32_t MA, uint32_t MB, bool last, double* gpu_ms);
    // Three chunks of M0, M1, M2 tokens with input, output, and shared-expert projections on the ANE (2-phase interleaved).
    void run_triple(const int* tokens, uint32_t M0, uint32_t M1, uint32_t M2, bool last, double* gpu_ms);
    void dump_files(const int* tokens, uint32_t M);
    void dump_alloc(uint32_t rows);
    void load_mtp(const std::string& model_dir, const std::string& mtp_dir, int depth);
    void encode_commit(id<MTLComputeCommandEncoder> enc);
    void encode_mtp_layer(id<MTLComputeCommandEncoder> enc, uint32_t rows, uint32_t pos0, size_t e_row0);
    void encode_embed_gpu(id<MTLComputeCommandEncoder> enc, id ids, uint32_t rows, size_t e_row0);
    void encode_draft_head(id<MTLComputeCommandEncoder> enc);   // final mixer on hlast, then the head -> mtp.argmax[0]
    // hm: the main-model streams of the call's rows (h, or the second chunk's h1 with the ANE).
    void encode_mtp_sync(id<MTLComputeCommandEncoder> enc, const int* tokens, uint32_t M, uint32_t pos_before, bool last, bool verify,
                         id hm);
    void mtp_after(bool last, bool verify);   // after a call's last command buffer: the next round's first draft
    double run_mtp_step(uint32_t pos0, int token, bool from_pend, bool wait = true);
    double wait_mtp_step();   // waits for chain_cb; returns its GPU ms
    void reset_state();       // reset() past the wait for a draft step
    void fail_reset();        // after a call failed part-way: reset(), ignoring a failed draft step
    double run_mtp_rows(uint32_t h_row0, uint32_t rows, const int* next_tokens);
    // The last draft's probability under the softmax over its rescored BitScreen candidates (1 with the Q4 head).
    float draft_conf() const {
        if (!mtp.bs) return 1.0f;
        const float* l = static_cast<const float*>([(id<MTLBuffer>)mtp.bs_y contents]);
        const uint32_t n = std::min<uint32_t>(256u, *static_cast<const uint32_t*>([(id<MTLBuffer>)mtp.bs_cnt contents]));
        float mx = -INFINITY;
        for (uint32_t i = 0; i < n; ++i) mx = std::max(mx, l[i]);
        if (!(mx > -INFINITY)) return 0.0f;
        double sum = 0.0;
        for (uint32_t i = 0; i < n; ++i) sum += std::exp(double(l[i]) - double(mx));
        return static_cast<float>(1.0 / sum);
    }
};

namespace {

int64_t cfg_int(const Json& tc, const char* key, int64_t def) { return tc.contains(key) ? tc[key].as_int(def) : def; }
inline uint32_t ceil_div_u(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

// Runs f when the scope is left by an exception (not on a normal exit).
class OnUnwind {
public:
    explicit OnUnwind(std::function<void()> f) : f_(std::move(f)), n_(std::uncaught_exceptions()) {}
    ~OnUnwind() {
        if (std::uncaught_exceptions() > n_) f_();
    }
    OnUnwind(const OnUnwind&) = delete;
    OnUnwind& operator=(const OnUnwind&) = delete;

private:
    std::function<void()> f_;
    int n_;
};

// MOMETAL_QWEN4_TEST_THROW=<layer> (tests only): run_chunk and run_pair throw while encoding that layer, with an encoder
// open and earlier command buffers committed. -1 when unset.
int test_throw_layer() {
    const char* e = std::getenv("MOMETAL_QWEN4_TEST_THROW");
    return (e != nullptr && *e != 0) ? std::atoi(e) : -1;
}

// Normalizes mlx-vlm Qwen4 checkpoints in-memory so downstream loaders see the standard mlx-lm layout:
//  1) Strips the "language_model." prefix.
//  2) Concatenates separate block_inject_weight.{weight,scales,biases} onto input_mix_weight_down.
//  3) Folds +1.0 into Gemma-style RMSNorm weights (all norms except linear_attn.norm) when block_inject_weight was unfused.
//  4) Dequantizes quantized mlp.gate routers (e.g. 8-bit g64) to BF16 and re-packs 8-bit mlp.shared_expert_gate to Q4_g64.
void normalize_qwen4_vlm_weights(id<MTLDevice> dev, SafetensorsStore& store, int n_layers, const std::vector<bool>& is_attn,
                                 const std::vector<int>& ple_layers) {
    const bool stripped_vlm = store.has("language_model.lm_head.weight") ||
                              store.has("language_model.model.hyper_connection_mixer.hc_norm.weight");
    if (stripped_vlm) store.strip_key_prefix("language_model.");

    auto bf16_to_f32 = [](uint16_t b) -> float {
        const uint32_t u = static_cast<uint32_t>(b) << 16;
        float v = 0.0f;
        std::memcpy(&v, &u, 4);
        return v;
    };
    auto f32_to_bf16 = [](float v) -> uint16_t {
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
        u += 0x7FFFu + ((u >> 16) & 1u);
        return static_cast<uint16_t>(u >> 16);
    };
    auto read_sb = [&](const TensorView& tv, size_t idx) -> float {
        if (tv.dtype == DType::BF16) {
            uint16_t b = 0;
            std::memcpy(&b, tv.host_ptr + idx * 2u, 2);
            return bf16_to_f32(b);
        }
        if (tv.dtype == DType::F16) {
            __fp16 h = 0;
            std::memcpy(&h, tv.host_ptr + idx * 2u, 2);
            return static_cast<float>(h);
        }
        float v = 0.0f;
        std::memcpy(&v, tv.host_ptr + idx * 4u, 4);
        return v;
    };
    auto dequant_affine_g64 = [&](const TensorView& w, const TensorView& s, const TensorView& b,
                                  std::vector<float>& out, uint32_t& rows, uint32_t& cols) {
        if (w.dtype != DType::U32 || w.shape.size() != 2 || s.shape.size() != 2 || b.shape != s.shape || s.shape[0] != w.shape[0])
            throw std::runtime_error("qwen4: unsupported quantized router tensor shape/dtype");
        rows = static_cast<uint32_t>(w.shape[0]);
        const uint32_t groups = static_cast<uint32_t>(s.shape[1]);
        const uint32_t w_words = static_cast<uint32_t>(w.shape[1]);
        cols = groups * 64u;
        if (cols == 0 || (w_words * 32u) % cols != 0) throw std::runtime_error("qwen4: quantized router width mismatch");
        const uint32_t bits = (w_words * 32u) / cols;
        if (bits != 8u && bits != 4u) throw std::runtime_error("qwen4: unsupported router quantization bits " + std::to_string(bits));
        const uint32_t per_word = 32u / bits;
        const uint32_t mask = (1u << bits) - 1u;
        const uint32_t words_per_g = 64u / per_word;
        out.resize(static_cast<size_t>(rows) * cols);
        for (uint32_t r = 0; r < rows; ++r) {
            const uint8_t* wr = w.host_ptr + static_cast<size_t>(r) * w_words * 4u;
            float* dst = out.data() + static_cast<size_t>(r) * cols;
            for (uint32_t g = 0; g < groups; ++g) {
                const float sc = read_sb(s, static_cast<size_t>(r) * groups + g);
                const float bi = read_sb(b, static_cast<size_t>(r) * groups + g);
                for (uint32_t wi = 0; wi < words_per_g; ++wi) {
                    uint32_t word = 0;
                    std::memcpy(&word, wr + (static_cast<size_t>(g) * words_per_g + wi) * 4u, 4);
                    for (uint32_t k = 0; k < per_word; ++k) {
                        const uint32_t q = (word >> (k * bits)) & mask;
                        dst[g * 64u + wi * per_word + k] = static_cast<float>(q) * sc + bi;
                    }
                }
            }
        }
    };

    int fused_hc = 0, folded_norms = 0, deq_gates = 0, req_sh = 0;
    for (int i = 0; i < n_layers; ++i) {
        const std::string p = "model.layers." + std::to_string(i);
        for (const char* sub : {".attn_hyper_connection", ".mlp_hyper_connection"}) {
            const std::string hc = p + sub;
            if (!store.has(hc + ".block_inject_weight.weight")) continue;
            for (const char* sfx : {".weight", ".scales", ".biases"}) {
                const TensorView dn = store.get(hc + ".input_mix_weight_down" + sfx);
                const TensorView ij = store.get(hc + ".block_inject_weight" + sfx);
                if (dn.dtype != ij.dtype || dn.shape.size() != 2 || ij.shape.size() != 2 || dn.shape[1] != ij.shape[1])
                    throw std::runtime_error("qwen4: " + hc + " input_mix_weight_down and block_inject_weight shape/dtype mismatch");
                std::vector<uint8_t> cat(dn.nbytes + ij.nbytes);
                std::memcpy(cat.data(), dn.host_ptr, dn.nbytes);
                std::memcpy(cat.data() + dn.nbytes, ij.host_ptr, ij.nbytes);
                store.add_owned_tensor(dev, hc + ".input_mix_weight_down" + sfx, dn.dtype, {dn.shape[0] + ij.shape[0], dn.shape[1]},
                                       cat.data(), cat.size());
            }
            ++fused_hc;
        }
    }

    if (fused_hc > 0) {
        auto fold_norm = [&](const std::string& key) {
            if (!store.has(key)) return;
            const TensorView tv = store.get(key);
            if (tv.dtype != DType::BF16) throw std::runtime_error("qwen4: expected bf16 norm weight for " + key);
            const size_t n = static_cast<size_t>(tv.numel());
            std::vector<uint16_t> out(n);
            for (size_t j = 0; j < n; ++j) {
                uint16_t b = 0;
                std::memcpy(&b, tv.host_ptr + j * 2u, 2);
                out[j] = f32_to_bf16(bf16_to_f32(b) + 1.0f);
            }
            store.add_owned_tensor(dev, key, DType::BF16, tv.shape, out.data(), out.size() * 2u);
            ++folded_norms;
        };
        fold_norm("model.hyper_connection_mixer.hc_norm.weight");
        for (int i = 0; i < n_layers; ++i) {
            const std::string p = "model.layers." + std::to_string(i);
            fold_norm(p + ".attn_hyper_connection.hc_norm.weight");
            fold_norm(p + ".mlp_hyper_connection.hc_norm.weight");
            if (is_attn[static_cast<size_t>(i)]) {
                fold_norm(p + ".self_attn.q_norm.weight");
                fold_norm(p + ".self_attn.k_norm.weight");
                fold_norm(p + ".self_attn.indexer.q_layernorm.weight");
                fold_norm(p + ".self_attn.indexer.k_layernorm.weight");
            }
        }
        for (int l : ple_layers) {
            const std::string pl = "model.layers." + std::to_string(l) + ".ple.";
            fold_norm(pl + "norm_key.weight");
            fold_norm(pl + "norm_query.weight");
            fold_norm(pl + "norm_conv.weight");
        }
    }

    for (int i = 0; i < n_layers; ++i) {
        const std::string p = "model.layers." + std::to_string(i);
        const std::string gpre = p + ".mlp.gate";
        if (store.has(gpre + ".scales") && store.get(gpre + ".weight").dtype == DType::U32) {
            std::vector<float> f32;
            uint32_t rows = 0, cols = 0;
            dequant_affine_g64(store.get(gpre + ".weight"), store.get(gpre + ".scales"), store.get(gpre + ".biases"), f32, rows, cols);
            std::vector<uint16_t> bf16(f32.size());
            for (size_t j = 0; j < f32.size(); ++j) bf16[j] = f32_to_bf16(f32[j]);
            store.add_owned_tensor(dev, gpre + ".weight", DType::BF16, {rows, cols}, bf16.data(), bf16.size() * 2u);
            ++deq_gates;
        }
        const std::string spre = p + ".mlp.shared_expert_gate";
        if (store.has(spre + ".scales")) {
            const TensorView sw = store.get(spre + ".weight"), ss = store.get(spre + ".scales"), sb = store.get(spre + ".biases");
            if (sw.dtype == DType::U32 && sw.shape.size() == 2 && ss.shape.size() == 2 && sw.shape[1] * 8 != ss.shape[1] * 64) {
                std::vector<float> f32;
                uint32_t rows = 0, cols = 0;
                dequant_affine_g64(sw, ss, sb, f32, rows, cols);
                const uint32_t groups = cols / 64u, words = cols / 8u;
                std::vector<uint32_t> q4w(static_cast<size_t>(rows) * words, 0u);
                std::vector<uint16_t> q4s(static_cast<size_t>(rows) * groups, 0u);
                std::vector<uint16_t> q4b(static_cast<size_t>(rows) * groups, 0u);
                for (uint32_t r = 0; r < rows; ++r) {
                    for (uint32_t g = 0; g < groups; ++g) {
                        const float* src = f32.data() + static_cast<size_t>(r) * cols + g * 64u;
                        float lo = src[0], hi = src[0];
                        for (uint32_t j = 1; j < 64u; ++j) {
                            lo = std::min(lo, src[j]);
                            hi = std::max(hi, src[j]);
                        }
                        const float sc_raw = (hi > lo) ? ((hi - lo) / 15.0f) : 0.0f;
                        const uint16_t sc_bf = f32_to_bf16(sc_raw), bi_bf = f32_to_bf16(lo);
                        q4s[static_cast<size_t>(r) * groups + g] = sc_bf;
                        q4b[static_cast<size_t>(r) * groups + g] = bi_bf;
                        const float sc_q = bf16_to_f32(sc_bf), bi_q = bf16_to_f32(bi_bf);
                        for (uint32_t wi = 0; wi < 8u; ++wi) {
                            uint32_t word = 0u;
                            for (uint32_t k = 0; k < 8u; ++k) {
                                const float v = src[wi * 8u + k];
                                uint32_t q = 0u;
                                if (sc_q > 0.0f) {
                                    long qi = std::lround((v - bi_q) / sc_q);
                                    q = static_cast<uint32_t>(std::clamp<long>(qi, 0L, 15L));
                                }
                                word |= (q << (4u * k));
                            }
                            q4w[static_cast<size_t>(r) * words + g * 8u + wi] = word;
                        }
                    }
                }
                store.add_owned_tensor(dev, spre + ".weight", DType::U32, {rows, words}, q4w.data(), q4w.size() * 4u);
                store.add_owned_tensor(dev, spre + ".scales", DType::BF16, {rows, groups}, q4s.data(), q4s.size() * 2u);
                store.add_owned_tensor(dev, spre + ".biases", DType::BF16, {rows, groups}, q4b.data(), q4b.size() * 2u);
                ++req_sh;
            }
        }
    }

    if (stripped_vlm || fused_hc > 0 || deq_gates > 0 || req_sh > 0) {
        std::fprintf(stderr, "[qwen4] normalized mlx-vlm layout (prefix=%s, fused_hc=%d, folded_norms=%d, deq_gates=%d, q4_sh_gates=%d)\n",
                     stripped_vlm ? "language_model." : "none", fused_hc, folded_norms, deq_gates, req_sh);
    }
}

}  // namespace

Qwen4Model::Qwen4Model(MetalContext& ctx, const std::string& model_dir, int max_seq_len, const Qwen4AneConfig& ane_cfg,
                       const std::string& mtp_dir, int mtp_depth, bool enable_pld, int kv_bits, const std::string& dflash_dir,
                       const q4m::LoopOptions& loop_opt, const q4m::EditOptions& edit_opt)
    : impl_(std::make_unique<Impl>(ctx)) {
    Impl& I = *impl_;
    if (kv_bits != 16 && kv_bits != 8 && kv_bits != 4)
        throw std::runtime_error("Unsupported --kv-bits value for Qwen4 (expected 16, 8, or 4): " + std::to_string(kv_bits));
    I.pld_enabled = enable_pld;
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
    const uint64_t ws_bytes = ctx.recommended_max_working_set_size();
    uint64_t phys_ram = 0;
    {
        size_t rlen = sizeof(phys_ram);
        if (sysctlbyname("hw.memsize", &phys_ram, &rlen, nullptr, 0) != 0) phys_ram = 0;
    }
    // Prefill chunk: 2048 rows give the MoE ~64 rows per routed expert; scale down to 512 on tight-RAM Macs
    // (e.g. 24 GiB where macOS's default GPU working set is ~16-18 GiB) to save ~330 MiB of runtime scratch.
    dm.max_rows = (ws_bytes > 0 && ws_bytes < (22ull << 30)) ? 512u : 2048u;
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
    bd.kv_bits = static_cast<uint32_t>(kv_bits);
    bd.paged_kv = true;
    bd.bkeys_f16 = (std::getenv("MOMETAL_QWEN4_BKEYS_F32") == nullptr);
    // QSA indexer (one key head: indexer_kv_heads 1). Paged KV slabs grow lazily via RadixKvPool up to 1M tokens.
    q4m::QsaDims& qd = bd.qsa_dims;
    qd.D = dm.D;
    qd.IH = static_cast<uint32_t>(cfg_int(tc, "indexer_n_heads", 4));
    qd.ID = static_cast<uint32_t>(cfg_int(tc, "indexer_head_dim", 128));
    qd.compress = static_cast<uint32_t>(cfg_int(tc, "indexer_compress_ratio", 4));
    if (qd.compress == 0 || cfg_int(tc, "indexer_kv_heads", 1) != 1) throw std::runtime_error("qwen4: the QSA indexer needs indexer_kv_heads 1");
    qd.topk = static_cast<uint32_t>(cfg_int(tc, "indexer_budget", 2048) / qd.compress);
    const int64_t max_pos = cfg_int(tc, "max_position_embeddings", 1048576);
    I.ctx_limit = static_cast<int>(std::min<int64_t>(max_seq_len > 0 ? max_seq_len : kDefaultMaxContext, max_pos));
    if (I.ctx_limit <= 0) throw std::runtime_error("qwen4: the context limit must be positive");
    bd.kv_capacity = static_cast<uint32_t>(std::min(I.ctx_limit, 1024));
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

    I.loop.init(dev, loop_opt, dm, n_layers, model_dir);
    I.load_edit(dev, edit_opt, n_layers);

    // Start ANE pack loading concurrently with weight mmap, Metal kgen compilation, PLE and MTP setup.
    // Pure-recurrence loop adapters have zero core LoRAs, so existing ANE linear packs cover every looped visit too.
    std::string ane_fmt_bg, ane_err_bg;
    std::unique_ptr<q4m::AneProj> ane_bg;
    std::thread ane_thread;
    OnUnwind join_ane([&]() {
        if (ane_thread.joinable()) ane_thread.join();
    });
    if (I.loop.active()) {
        const q4m::LoopConfig& lc = I.loop.config();
        for (int pl : ple_layers)
            if (pl >= lc.core_start && pl < lc.core_end) I.loop_ple_in_core = true;
        if (I.loop_ple_in_core) {
            throw std::runtime_error(
                "qwen4: looped execution with PLE layers inside the looped core [" +
                std::to_string(lc.core_start) + ", " + std::to_string(lc.core_end) +
                ") is unsupported (disable --loop or exclude PLE layers from the core)");
        }
    }
    if (!ane_cfg.dir.empty() && !I.loop_ple_in_core) {
        const uint32_t out_in = (bd.Hv * bd.Dv == bd.Hq * bd.Dh) ? (bd.Hv * bd.Dv) : 0u;
        const uint32_t ch_bg[q4m::AneProj::PLANES] = {
            dm.D, bd.C() + bd.Hv * bd.Dv, 2u * bd.Hq * bd.Dh + 2u * bd.Hkv * bd.Dh, dm.D, out_in};
        const int max_chunk_bg = static_cast<int>(dm.max_rows);
        ane_thread = std::thread([dev, ane_cfg, is_attn, ch_bg, max_chunk_bg, &ane_bg, &ane_fmt_bg, &ane_err_bg]() {
            @autoreleasepool {
                try {
                    std::string fmt = ane_cfg.format;
                    for (const char* f : {"f16", "i8"}) {
                        NSString* p = [NSString stringWithUTF8String:(ane_cfg.dir + "/L0_in_" + f + ".mlmodelc").c_str()];
                        if (fmt.empty() && [[NSFileManager defaultManager] fileExistsAtPath:p]) fmt = f;
                    }
                    if (fmt.empty()) throw std::runtime_error("no L0_in_<format>.mlmodelc in " + ane_cfg.dir);
                    ane_fmt_bg = fmt;
                    ane_bg = std::make_unique<q4m::AneProj>(dev, ane_cfg.dir, fmt, is_attn, ch_bg, max_chunk_bg, ane_cfg.verified);
                } catch (const std::exception& e) {
                    ane_err_bg = e.what();
                    ane_bg.reset();
                }
            }
        });
    }

    // ---- weights
    std::vector<std::string> skip = {"model.vision_tower.", "model.visual.", "vision_tower.", "visual.", "mtp.", "model.mtp.",
                                     "model.embed_tokens.", "language_model.model.embed_tokens."};
    for (int l : ple_layers) {
        skip.push_back("model.layers." + std::to_string(l) + ".ple.ple_embedding.");
        skip.push_back("language_model.model.layers." + std::to_string(l) + ".ple.ple_embedding.");
    }
    I.store.load_dir(ctx.device(), model_dir, skip, /*prefetch_now=*/true, /*allow_unaligned_q4=*/true);
    normalize_qwen4_vlm_weights(dev, I.store, n_layers, is_attn, ple_layers);
    if (!I.embed.open(model_dir, "model.embed_tokens") && !I.embed.open(model_dir, "language_model.model.embed_tokens"))
        throw std::runtime_error("qwen4: model.embed_tokens not found in " + model_dir);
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
    I.exec_steps.clear();
    if (!I.loop.active()) {
        I.exec_steps.reserve(static_cast<size_t>(n_layers));
        for (int i = 0; i < n_layers; ++i) {
            Impl::ExecStep st;
            st.layer_idx = static_cast<size_t>(i);
            st.state = I.layers[static_cast<size_t>(i)].state;
            st.is_final_pass = true;
            I.exec_steps.push_back(st);
        }
    } else {
        const q4m::LoopConfig& lc = I.loop.config();
        const int cs = lc.core_start, ce = lc.core_end, T = lc.num_passes;
        const bool want_cd = (lc.loop_cd_omega != 0.0f);
        const bool cd_ref_first = (lc.loop_cd_ref == "first");
        I.exec_steps.reserve(static_cast<size_t>(cs + (ce - cs) * T + (n_layers - ce)));
        for (int i = 0; i < cs; ++i) {
            Impl::ExecStep st;
            st.layer_idx = static_cast<size_t>(i);
            st.state = I.layers[static_cast<size_t>(i)].state;
            st.is_final_pass = true;
            I.exec_steps.push_back(st);
        }
        for (int p = 0; p < T; ++p) {
            for (int i = cs; i < ce; ++i) {
                const Impl::Layer& L = I.layers[static_cast<size_t>(i)];
                Impl::ExecStep st;
                st.layer_idx = static_cast<size_t>(i);
                st.pass = p;
                st.state = (p == 0) ? L.state : (L.attn ? n_attn++ : n_gdn++);
                st.save_anchor = (p == 0 && i == cs);
                st.workspace_entry = (p >= 1 && i == cs);
                st.cross_mixer = (p >= 1 && I.loop.has_mixer(i));
                st.save_s0 = (want_cd && T >= 3 && cd_ref_first && p == 0 && i == ce - 1);
                st.save_sprev = (p + 1 < T && i == ce - 1);
                st.apply_loop_cd = (want_cd && p + 1 == T && i == ce - 1);
                st.is_final_pass = (p + 1 == T);
                I.exec_steps.push_back(st);
            }
        }
        for (int i = ce; i < n_layers; ++i) {
            Impl::ExecStep st;
            st.layer_idx = static_cast<size_t>(i);
            st.state = I.layers[static_cast<size_t>(i)].state;
            st.is_final_pass = true;
            I.exec_steps.push_back(st);
        }
    }

    // ---- parts and kernels (compile HyperConn, MoE, PLE, and Branches concurrently)
    std::exception_ptr ex_hc, ex_moe;
    std::thread th_hc([&]() {
        @autoreleasepool {
            try { I.hc.init(dev, dm); } catch (...) { ex_hc = std::current_exception(); }
        }
    });
    std::thread th_moe([&]() {
        @autoreleasepool {
            try { I.moe.init(dev, dm); } catch (...) { ex_moe = std::current_exception(); }
        }
    });
    std::exception_ptr ex_main;
    try {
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
        I.load_dflash(model_dir, dflash_dir);
        if (!I.df.on) I.load_mtp(model_dir, mtp_dir, mtp_depth);
        if (I.mtp.on)
            for (const q4m::Q4W* w : {&I.mtp.fc_e, &I.mtp.fc_h, &I.mtp.at.q, &I.mtp.at.k, &I.mtp.at.v, &I.mtp.at.o, &I.mtp.at.idx.proj,
                                      &I.mtp.at.idx.proj_k})
                linears.push_back(w);
        I.br.init(dev, bd, linears, &I.lm_head, ctx.estimated_gpu_cores(), ctx.estimated_bandwidth_gbs());
    } catch (...) {
        ex_main = std::current_exception();
    }
    th_hc.join();
    th_moe.join();
    for (const std::exception_ptr& e : {ex_main, ex_hc, ex_moe})
        if (e) std::rethrow_exception(e);
    for (int j = 0; j < n_gdn; ++j) I.gdn.push_back(I.br.new_gdn_state());
    for (int j = 0; j < n_attn; ++j) I.kv.push_back(I.br.new_kv_cache());

    // ---- activations
    auto buf = [&](size_t bytes, bool shared) {
        id b = [dev newBufferWithLength:std::max<size_t>(bytes, 16)
                                options:(shared ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate)];
        if (b == nil) throw std::runtime_error("qwen4: buffer allocation failed");
        return b;
    };
    const size_t max_pages = (static_cast<size_t>(I.ctx_limit) + RadixKvPool::PAGE_TOK - 1u) >> RadixKvPool::PAGE_SHIFT;
    I.buf_kv_pt = buf(std::max<size_t>(max_pages, 64u) * sizeof(uint32_t), true);
    std::memset([(id<MTLBuffer>)I.buf_kv_pt contents], 0, [(id<MTLBuffer>)I.buf_kv_pt length]);
    if (!I.kv.empty()) {
        const uint32_t s0 = RadixKvPool::SLAB_SCHEDULE[0];
        if (!I.alloc_kv_slab(0u, s0, /*is_mtp=*/false)) throw std::runtime_error("qwen4: failed to allocate initial KV slab");
        I.kv_pool.register_slab(0u, s0);
    }
    const size_t R = dm.max_rows;
    I.e = buf(R * dm.D * 4, true);
    I.h = buf(R * dm.HC * dm.D * 4, false);
    I.x = buf(R * dm.D * 2, false);
    I.y = buf(R * dm.D * 4, false);
    I.inject = buf(R * dm.HC * 4, false);
    I.h_last = buf(size_t(dm.HC) * dm.D * 4, false);
    if (I.loop.active()) {
        const q4m::LoopConfig& lc = I.loop.config();
        I.h_anchor = buf(R * dm.HC * dm.D * 4, false);
        I.h_sprev = buf(R * dm.HC * dm.D * 4, false);
        if (lc.loop_cd_omega != 0.0f && lc.num_passes >= 3 && lc.loop_cd_ref == "first")
            I.h_s0 = buf(R * dm.HC * dm.D * 4, false);
    }
    I.logits = buf(size_t(vocab) * 4, true);
    I.argmax = buf(16, true);
    if (I.mtp.on) {
        Impl::Mtp& T = I.mtp;
        I.mtp_has_qsa = (T.at.idx.proj.out != 0);
        T.kv = I.br.new_kv_cache();
        I.buf_mtp_pt = buf(std::max<size_t>(max_pages, 64u) * sizeof(uint32_t), true);
        std::memset([(id<MTLBuffer>)I.buf_mtp_pt contents], 0, [(id<MTLBuffer>)I.buf_mtp_pt length]);
        {
            const uint32_t s0 = RadixKvPool::SLAB_SCHEDULE[0];
            if (!I.alloc_kv_slab(0u, s0, /*is_mtp=*/true)) throw std::runtime_error("qwen4: failed to allocate initial MTP KV slab");
            I.mtp_pool.register_slab(0u, s0);
        }
        for (int j = 0; j < n_gdn; ++j) T.gv.push_back(I.br.new_gdn_verify());
        const size_t D = dm.D, HCD = size_t(dm.HC) * dm.D;
        T.e = buf(2 * R * D * 4, true);
        T.ne = buf(R * D * 2, false);
        T.fe = buf(R * D * 4, false);
        T.nh = buf(R * HCD * 2, false);
        T.fh = buf(R * HCD * 4, false);
        T.h = buf(R * HCD * 4, false);
        T.hin = buf(R * HCD * 4, false);
        T.hlast = buf(HCD * 4, false);
        T.hpend = buf(HCD * 4, false);
        T.dtok = buf(size_t(q4m::Branches::kVerifyRows) * 4, true);
        T.nacc = buf(16, true);
        T.logits = buf(size_t(vocab) * 4, false);
        T.argmax = buf(16, true);
        T.vlogits = buf(size_t(q4m::Branches::kVerifyRows) * vocab * 4, false);
        T.vargmax = buf(size_t(q4m::Branches::kVerifyRows) * 4, true);
        I.init_verify_compact(dev);
        // BitScreen draft head over the first bs_vocab rows (all whole 2048-row blocks) and the first bs_small rows, the
        // EOS ids past them as extra candidates (see Mtp::bs_small).
        const char* head_env = std::getenv("MOMETAL_QWEN4_MTP_HEAD");
        T.bs = !(head_env != nullptr && std::string(head_env) == "q4") && vocab >= 4096 && dm.D % 64 == 0 && dm.D <= 8192;
        T.bs_vocab = static_cast<uint32_t>(vocab) / 2048u * 2048u;
        T.bs_small = 98304u;
        if (const char* e = std::getenv("MOMETAL_QWEN4_MTP_BS_VOCAB"))
            T.bs_small = std::max<uint32_t>(static_cast<uint32_t>(std::strtoul(e, nullptr, 10)) / 2048u * 2048u, 4096u);
        if (T.bs_small >= T.bs_vocab) T.bs_small = 0;
        const uint32_t KW = dm.D / 32u;
        @autoreleasepool {
            id<MTLLibrary> tfc_lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_ops_m30.metallib");
            if (tfc_lib == nil) throw std::runtime_error("qwen4: embedded tfc_ops_m30.metallib unavailable for MTP helpers");
            T.rms_e = q4m::make_tfc_pipeline(
                dev, tfc_lib, "tfc_rmsnorm_rows",
                {{mi::fc::FC_DIM_D, static_cast<uint32_t>(D)}},
                {{mi::fc::FC_OUT_F16, true}, {mi::fc::FC_NORM_PLUS_ONE, false}});
            T.rms_h = q4m::make_tfc_pipeline(
                dev, tfc_lib, "tfc_rmsnorm_rows",
                {{mi::fc::FC_DIM_D, static_cast<uint32_t>(HCD)}},
                {{mi::fc::FC_OUT_F16, true}, {mi::fc::FC_NORM_PLUS_ONE, false}});
            T.fuse = q4m::make_tfc_pipeline(
                dev, tfc_lib, "tfc_mtp_fuse",
                {{mi::fc::FC_DIM_D, static_cast<uint32_t>(D)}, {mi::fc::FC_HC_BRANCHES, dm.HC}});
            T.p_embed = q4m::make_tfc_pipeline(
                dev, tfc_lib, "tfc_embed_q4_rows",
                {{mi::fc::FC_DIM_D, dm.D}, {mi::fc::FC_DIM_VOCAB, T.emb.out}});
            T.p_pick = q4m::make_tfc_pipeline(
                dev, tfc_lib, "tfc_mtp_pick",
                {{mi::fc::FC_DIM_D, static_cast<uint32_t>(D)}, {mi::fc::FC_HC_BRANCHES, dm.HC}});
            if (T.bs) {
                std::vector<std::string> parts{
                    kgen::prelude(), kgen::head_helpers(), kgen::bs_build("q4_bs_build", dm.D),
                    kgen::bs_quant_x("q4_bs_quant_x", dm.D), kgen::bs_score("q4_bs_score1", dm.D, 1),
                    kgen::bs_select("q4_bs_select"), kgen::bs_rescore("q4_bs_rescore", dm.D),
                    kgen::argmax2("q4_bs_argmax2")};
                id<MTLLibrary> lib = q4m::compile_library(dev, q4m::join_src(parts), "MTP BitScreen draft head");
                T.p_quant = q4m::make_pipeline(dev, lib, "q4_bs_quant_x");
                T.p_score = q4m::make_pipeline(dev, lib, "q4_bs_score1");
                T.p_select = q4m::make_pipeline(dev, lib, "q4_bs_select");
                T.p_rescore = q4m::make_pipeline(dev, lib, "q4_bs_rescore");
                T.p_argmax = q4m::make_pipeline(dev, lib, "q4_bs_argmax2");
                T.bs_w = buf(size_t(T.bs_vocab) * KW * 4, false);
                T.bs_meta = buf(size_t(T.bs_vocab) * 8, false);
                if (T.bs_small != 0) {
                    T.bs_w_small = buf(size_t(T.bs_small) * KW * 4, false);
                    T.bs_meta_small = buf(size_t(T.bs_small) * 8, false);
                }
                T.bs_xbp = buf(size_t(3) * KW * 4, false);
                T.bs_xpc = buf(16, false);
                T.bs_top2 = buf(size_t(4096) * 8, false);
                T.bs_cands = buf(size_t(256) * 4, false);
                T.bs_cnt = buf(16, true);
                T.bs_ex = buf(size_t(128) * 4, true);
                T.bs_y = buf(size_t(256) * 4, true);
                T.bs_parts = buf(size_t(64) * 8, false);
                // sign(W) bits and row statistics of each table, once (the layout depends on the row count).
                id<MTLComputePipelineState> build = (id<MTLComputePipelineState>)q4m::make_pipeline(dev, lib, "q4_bs_build");
                id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:build];
                for (int t = 0; t < (T.bs_small != 0 ? 2 : 1); ++t) {
                    const uint32_t rows = t == 0 ? T.bs_vocab : T.bs_small;
                    bind_buffers(enc, {I.lm_head.w, I.lm_head.s, I.lm_head.b, t == 0 ? T.bs_w : T.bs_w_small, t == 0 ? T.bs_meta : T.bs_meta_small});
                    [enc setBytes:&rows length:sizeof(uint32_t) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(q4m::ceil_div(rows, 4u), 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                MetalContext::check_command_buffer(cb, "qwen4 MTP BitScreen build");
            }
        }
    }

    if (I.df.on) I.init_dflash_runtime(dev, n_gdn, vocab);

    // ---- ANE prefill (launched concurrently above)
    if (!ane_cfg.dir.empty() && !I.loop_ple_in_core) {
        if (ane_thread.joinable()) ane_thread.join();
        if (ane_bg) {
            I.ane = std::move(ane_bg);
            I.ane_min = std::max(2, ane_cfg.min_tokens);
            I.e1 = buf(R * dm.D * 4, true);
            I.h1 = buf(R * dm.HC * dm.D * 4, false);
            I.x1 = buf(R * dm.D * 2, false);
            I.y1 = buf(R * dm.D * 4, false);
            I.inject1 = buf(R * dm.HC * 4, false);
            if (I.loop.active()) {
                I.h_anchor1 = buf(R * dm.HC * dm.D * 4, false);
                I.h_sprev1  = buf(R * dm.HC * dm.D * 4, false);
                if (I.h_s0 != nil) I.h_s01 = buf(R * dm.HC * dm.D * 4, false);
            }
            if (I.ane->has_out()) {
                I.e2 = buf(R * dm.D * 4, true);
                I.h2 = buf(R * dm.HC * dm.D * 4, false);
                I.x2 = buf(R * dm.D * 2, false);
                I.y2 = buf(R * dm.D * 4, false);
                I.inject2 = buf(R * dm.HC * 4, false);
                if (I.loop.active()) {
                    I.h_anchor2 = buf(R * dm.HC * dm.D * 4, false);
                    I.h_sprev2  = buf(R * dm.HC * dm.D * 4, false);
                    if (I.h_s0 != nil) I.h_s02 = buf(R * dm.HC * dm.D * 4, false);
                }
            }
            const size_t n_packs = I.layers.size() * (1u + (I.ane->has_sh() ? 1u : 0u) + (I.ane->has_out() ? 1u : 0u));
            std::fprintf(stderr, "[qwen4] ANE prefill: %zu packs (%s, %d rows%s%s%s) from %s, loaded in %.0f ms\n",
                         n_packs, ane_fmt_bg.c_str(), I.ane->rows(), I.ane->has_sh() ? ", sh" : "",
                         I.ane->has_out() ? ", out" : "", I.loop.active() ? ", loop-aware" : "",
                         ane_cfg.dir.c_str(), I.ane->load_ms());
        } else {
            std::fprintf(stderr, "[qwen4] ANE prefill unavailable (%s); running on the GPU only\n", ane_err_bg.c_str());
            I.ane.reset();
        }
    }
    reset();
    {
        auto sum_buf_bytes = [](const std::vector<id>& v) -> uint64_t {
            uint64_t s = 0;
            for (id b : v)
                if (b != nil) s += static_cast<uint64_t>([(id<MTLBuffer>)b length]);
            return s;
        };
        const uint64_t weight_bytes = sum_buf_bytes(I.store.mtl_buffers());
        uint64_t est_gpu_bytes = weight_bytes + sum_buf_bytes(I.resident_slab_bufs) + (256ull << 20);
        if (I.df.on && I.df.engine) est_gpu_bytes += I.df.engine->gpu_weight_bytes() + I.df.engine->gpu_codebook_bytes();
        if (I.mtp.on) est_gpu_bytes += sum_buf_bytes(I.mtp.store.mtl_buffers()) + sum_buf_bytes(I.mtp.estore.mtl_buffers());
        const bool over_ws = (ws_bytes > 0 && est_gpu_bytes > ws_bytes);
        if (phys_ram > 0 && weight_bytes >= phys_ram) {
            std::fprintf(stderr, "[qwen4] Warning: wired model weights (%.1f GiB) meet or exceed system RAM (%.0f GiB); "
                                 "Qwen4-35B-A3B requires at least 24 GiB RAM\n",
                         double(weight_bytes) / double(1ull << 30), double(phys_ram) / double(1ull << 30));
        } else if (over_ws) {
            const uint64_t suggest_mb = ((est_gpu_bytes + (1536ull << 20)) >> 20);
            std::fprintf(stderr, "[qwen4] Warning: GPU working set (~%.1f GiB) exceeds macOS's default Metal wired limit "
                                 "(%.1f GiB of %.0f GiB RAM).\n"
                                 "[qwen4] If Metal fails with OutOfMemory, raise the wired limit: "
                                 "sudo sysctl iogpu.wired_limit_mb=%llu%s\n",
                         double(est_gpu_bytes) / double(1ull << 30),
                         double(ws_bytes) / double(1ull << 30),
                         double(phys_ram) / double(1ull << 30),
                         static_cast<unsigned long long>(suggest_mb),
                         I.df.on ? " (and/or pass --no-dflash)" : "");
        }
        if (ctx.supports_residency_set()) {
            auto push_vec = [&](const std::vector<id>& v) {
                for (id b : v)
                    if (b != nil) I.res_allocs.push_back(b);
            };
            auto push_list = [&](std::initializer_list<id> v) {
                for (id b : v)
                    if (b != nil) I.res_allocs.push_back(b);
            };
            // On Macs whose default Metal working set is below the model size (e.g. 24 GiB without raising
            // iogpu.wired_limit_mb), avoid pinning all weight shards permanently in the queue residency set;
            // weights are bound directly on encoders while paged KV slabs and scratch stay resident.
            if (!over_ws) push_vec(I.store.mtl_buffers());
            for (const q4m::GdnState& s : I.gdn) push_list({s.conv, s.ssm, s.conv_next});
            for (const q4m::KvCache& c : I.kv) push_list({c.buf_slab_table, c.idx.ring});
            push_list({I.buf_kv_pt, I.buf_mtp_pt, I.e, I.h, I.x, I.y, I.inject, I.h_last, I.logits, I.argmax,
                       I.h_anchor, I.h_sprev, I.h_s0, I.h_anchor1, I.h_sprev1, I.h_s01, I.h_anchor2, I.h_sprev2, I.h_s02,
                       I.e1, I.h1, I.x1, I.y1, I.inject1, I.e2, I.h2, I.x2, I.y2, I.inject2});
            if (I.loop.active()) push_vec(I.loop.resident_buffers());
            if (I.ane) push_vec(I.ane->all_buffers());
            if (I.mtp.on) {
                if (!over_ws) {
                    push_vec(I.mtp.store.mtl_buffers());
                    push_vec(I.mtp.estore.mtl_buffers());
                }
                push_list({I.mtp.kv.buf_slab_table, I.mtp.kv.idx.ring,
                           I.mtp.e, I.mtp.ne, I.mtp.fe, I.mtp.nh, I.mtp.fh, I.mtp.h, I.mtp.hin, I.mtp.hlast, I.mtp.hpend,
                           I.mtp.logits, I.mtp.argmax, I.mtp.dtok, I.mtp.nacc, I.mtp.vlogits, I.mtp.vargmax,
                           I.mtp.vcands, I.mtp.vcnt,
                           I.mtp.bs_w, I.mtp.bs_meta, I.mtp.bs_w_small, I.mtp.bs_meta_small,
                           I.mtp.bs_xbp, I.mtp.bs_xpc, I.mtp.bs_top2, I.mtp.bs_cands, I.mtp.bs_cnt, I.mtp.bs_ex, I.mtp.bs_y, I.mtp.bs_parts});
                for (const q4m::GdnVerify& gv : I.mtp.gv) push_list({gv.qkv[0], gv.qkv[1], gv.tape[0], gv.tape[1]});
            }
            if (I.df.on) {
                for (id b : I.df.k_cache) push_list({b});
                for (id b : I.df.v_cache) push_list({b});
                push_list({I.df.buf_capture, I.df.buf_h, I.df.buf_x, I.df.buf_x2, I.df.buf_dyn, I.df.buf_o,
                           I.df.buf_q, I.df.buf_k, I.df.buf_v, I.df.buf_q_h, I.df.buf_kn, I.df.buf_vn, I.df.buf_attn_out,
                           I.df.buf_split_o, I.df.buf_split_lse, I.df.buf_mlp_mid, I.df.buf_sk_part,
                           I.df.buf_topk_part, I.df.buf_topk_out, I.df.buf_sel_h, I.df.buf_draft_ids, I.df.buf_draft_dists,
                           I.df.buf_dummy, I.df.buf_seen_mask, I.df.buf_row_map,
                           I.df.bs_w, I.df.bs_meta, I.df.bs_w_small, I.df.bs_meta_small,
                           I.df.bs_xbp, I.df.bs_xpc, I.df.bs_top2, I.df.bs_cands, I.df.bs_cnt, I.df.bs_ex, I.df.bs_y, I.df.bs_parts,
                           I.mtp.vlogits, I.mtp.vargmax, I.mtp.vcands, I.mtp.vcnt});
                for (const q4m::GdnVerify& gv : I.mtp.gv) push_list({gv.qkv[0], gv.qkv[1], gv.tape[0], gv.tape[1]});
            }
            if (I.edit.on && I.edit.buf_b != nil) push_list({I.edit.buf_b});
            if (!I.res_allocs.empty()) ctx.add_resident_allocations(I.res_allocs, /*commit_now=*/true);
        }
    }

    // ---- info
    ModelInfo& info = I.info;
    info.arch = "qwen4";
    info.model_dir = model_dir;
    info.quant_desc = std::string("4-bit affine g64 (mlx), ") +
                      (kv_bits == 16 ? "f16" : ("kv" + std::to_string(kv_bits))) + " KV" +
                      (bd.bkeys_f16 ? "" : " (bk32)");
    if (I.loop.active()) {
        const q4m::LoopConfig& lc = I.loop.config();
        info.quant_desc += ", loop T=" + std::to_string(lc.num_passes);
        if (lc.loop_cd_omega != 0.0f) {
            char cdb[32];
            std::snprintf(cdb, sizeof(cdb), " cd=%.2f(%s)", lc.loop_cd_omega, lc.loop_cd_ref.c_str());
            info.quant_desc += cdb;
        }
    }
    if (I.edit.on) {
        char edb[96];
        std::snprintf(edb, sizeof(edb), ", edit r=%u s=%.2f #%08x", I.edit.rank, I.edit.max_s,
                      static_cast<uint32_t>(I.edit.fingerprint & 0xFFFFFFFFull));
        info.quant_desc += edb;
    }
    info.vocab_size = vocab;
    info.hidden_size = static_cast<int>(dm.D);
    info.num_layers = n_layers;
    info.num_visits = I.loop.active() ? static_cast<int>(I.exec_steps.size()) : 0;
    info.max_seq_len = I.ctx_limit;
    auto add_eos = [&](int id) {
        if (id >= 0 && std::find(info.eos_token_ids.begin(), info.eos_token_ids.end(), id) == info.eos_token_ids.end())
            info.eos_token_ids.push_back(id);
    };
    auto add_eos_json = [&](const Json& j) {
        if (!j.is_object() || !j.contains("eos_token_id")) return;
        const Json& e = j["eos_token_id"];
        if (e.is_array()) {
            for (const Json& v : e.as_array()) add_eos(static_cast<int>(v.as_int(-1)));
        } else if (e.is_number()) {
            add_eos(static_cast<int>(e.as_int(-1)));
        }
    };
    add_eos_json(cfg);
    {
        std::error_code ec;
        const std::string gcfg_path = model_dir + "/generation_config.json";
        if (std::filesystem::is_regular_file(gcfg_path, ec) && !ec) {
            try { add_eos_json(parse_json(read_file_to_string(gcfg_path))); } catch (...) {}
        }
    }
    add_eos(text_eos);
    if (I.df.on) {
        const uint32_t bs_lo = I.df.bs ? (I.df.bs_small != 0u ? I.df.bs_small : I.df.bs_vocab) : 0u;
        const uint32_t q4_lo = (I.df.small_vocab != 0u && I.df.buf_row_map != nil) ? I.df.small_vocab : 0u;
        uint32_t extra_lo = 0u;
        if (bs_lo != 0u && q4_lo != 0u) extra_lo = std::min(bs_lo, q4_lo);
        else extra_lo = bs_lo != 0u ? bs_lo : q4_lo;
        std::vector<uint32_t> extra;
        if (extra_lo != 0u) {
            auto push_extra = [&](int t) {
                if (t >= 0 && static_cast<uint32_t>(t) >= extra_lo && t < vocab)
                    extra.push_back(static_cast<uint32_t>(t));
            };
            for (int t : info.eos_token_ids) push_extra(t);
            {
                std::error_code ec;
                const std::string tcfg_path = model_dir + "/tokenizer_config.json";
                if (std::filesystem::is_regular_file(tcfg_path, ec) && !ec) {
                    try {
                        const Json tj = parse_json(read_file_to_string(tcfg_path));
                        if (tj.is_object() && tj.contains("added_tokens_decoder") && tj["added_tokens_decoder"].is_object()) {
                            for (const auto& kv : tj["added_tokens_decoder"].as_object()) {
                                char* endp = nullptr;
                                const long idv = std::strtol(kv.first.c_str(), &endp, 10);
                                if (endp != kv.first.c_str() && *endp == '\0') push_extra(static_cast<int>(idv));
                            }
                        }
                    } catch (...) {}
                }
            }
            std::sort(extra.begin(), extra.end());
            extra.erase(std::unique(extra.begin(), extra.end()), extra.end());
        }
        if (I.df.small_vocab != 0u && I.df.buf_row_map != nil) {
            std::vector<uint32_t> q4_ex;
            for (uint32_t t : extra)
                if (t >= I.df.small_vocab) q4_ex.push_back(t);
            if (q4_ex.size() > 256u) q4_ex.resize(256u);
            uint32_t* rmap = static_cast<uint32_t*>([(id<MTLBuffer>)I.df.buf_row_map contents]);
            for (uint32_t i = 0; i < I.df.small_vocab; ++i) rmap[i] = i;
            for (size_t i = 0; i < q4_ex.size(); ++i) rmap[I.df.small_vocab + i] = q4_ex[i];
            I.df.small_rows = I.df.small_vocab + static_cast<uint32_t>(q4_ex.size());
        }
        if (I.df.bs && I.df.bs_ex != nil) {
            std::vector<uint32_t> bs_ids;
            for (uint32_t t : extra)
                if (t >= bs_lo) bs_ids.push_back(t);
            std::sort(bs_ids.rbegin(), bs_ids.rend());   // largest first: IDs >= bs_vocab form a prefix
            if (bs_ids.size() > 128u) bs_ids.resize(128u);
            if (!bs_ids.empty()) std::memcpy([(id<MTLBuffer>)I.df.bs_ex contents], bs_ids.data(), bs_ids.size() * 4u);
            I.df.bs_extra_small = static_cast<uint32_t>(bs_ids.size());
            I.df.bs_extra = static_cast<uint32_t>(
                std::count_if(bs_ids.begin(), bs_ids.end(), [&](uint32_t t) { return t >= I.df.bs_vocab; }));
        }
        if (I.df.bs && I.df.bs_mode == 2) {
            std::fprintf(stderr,
                         "[qwen4] DFlash 2 draft head: BitScreen over %u (+%u special) rows%s\n",
                         I.df.bs_vocab, I.df.bs_extra,
                         I.df.bs_small != 0u
                             ? (", adaptive " + std::to_string(I.df.bs_small) + " (+" + std::to_string(I.df.bs_extra_small) +
                                " special) rows while <= 1/64 tokens past them").c_str()
                             : "");
        } else if (I.df.bs && I.df.small_vocab != 0u && I.df.buf_row_map != nil) {
            std::fprintf(stderr,
                         "[qwen4] DFlash 2 draft head: Q4 MMA over %u (+%u special) rows, BitScreen over %u (+%u special) rows for full vocab\n",
                         I.df.small_vocab, I.df.small_rows - I.df.small_vocab, I.df.bs_vocab, I.df.bs_extra);
        } else if (I.df.bs) {
            std::fprintf(stderr, "[qwen4] DFlash 2 draft head: BitScreen over %u (+%u special) rows\n",
                         I.df.bs_vocab, I.df.bs_extra);
        } else if (I.df.small_vocab != 0u && I.df.buf_row_map != nil) {
            std::fprintf(stderr,
                         "[qwen4] DFlash 2 draft head: Q4 MMA over %d rows, adaptive %u (+%u special) rows while <= 1/64 tokens past them\n",
                         vocab, I.df.small_vocab, I.df.small_rows - I.df.small_vocab);
        } else {
            std::fprintf(stderr, "[qwen4] DFlash 2 draft head: Q4 MMA over %d rows\n", vocab);
        }
    }
    if (I.mtp.on) {   // the EOS ids past the screened rows join every BitScreen candidate list
        Impl::Mtp& T = I.mtp;
        if (T.bs) {
            const uint32_t lo = T.bs_small != 0 ? T.bs_small : T.bs_vocab;
            std::vector<uint32_t> ids;
            for (int t : info.eos_token_ids)
                if (t >= 0 && static_cast<uint32_t>(t) >= lo && t < vocab && std::find(ids.begin(), ids.end(), uint32_t(t)) == ids.end())
                    ids.push_back(static_cast<uint32_t>(t));
            std::sort(ids.rbegin(), ids.rend());   // largest first: the ids past bs_vocab are a prefix
            if (ids.size() > 128u) ids.resize(128u);
            std::memcpy([(id<MTLBuffer>)T.bs_ex contents], ids.data(), ids.size() * 4u);
            T.bs_extra_small = static_cast<uint32_t>(ids.size());
            T.bs_extra = static_cast<uint32_t>(std::count_if(ids.begin(), ids.end(), [&](uint32_t t) { return t >= T.bs_vocab; }));
        }
        std::fprintf(stderr, "[qwen4] MTP draft head: %s\n",
                     T.bs ? ("BitScreen over " + std::to_string(T.bs_vocab) + " rows (" + std::to_string(T.bs_extra) + " extra ids)" +
                             (T.bs_small != 0 ? ", and over " + std::to_string(T.bs_small) + " rows (" + std::to_string(T.bs_extra_small) +
                                                    " extra ids) while at most 1/64 of the token ids are past them" : std::string()))
                                .c_str()
                          : "Q4 LM head");
    }
    info.mapped_weight_bytes = I.store.total_mapped_bytes();
    I.gdn_state_bytes = size_t(n_gdn) * (size_t(bd.conv_kernel - 1) * bd.C() + size_t(bd.Hv) * bd.Dv * bd.Dk) * 4u;
    I.update_kv_cache_bytes();
    info.load_time_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

Qwen4Model::~Qwen4Model() = default;

const ModelInfo& Qwen4Model::info() const { return impl_->info; }
int Qwen4Model::position() const { return impl_->pos; }

void Qwen4Model::reset() {
    Impl& I = *impl_;
    I.wait_mtp_step();   // a draft step still on the GPU (none outside mtp_round)
    I.reset_state();
}

void Qwen4Model::Impl::reset_state() {
    // Wait for any async RAM-snapshot blits reading gdn/ple/mtp/df buffers before zeroing them on the CPU.
    for (auto& s : ram_snapshots) {
        if (s.save_cb != nil) {
            [(id<MTLCommandBuffer>)s.save_cb waitUntilCompleted];
            s.save_cb = nil;
        }
    }
    for (const q4m::GdnState& s : gdn) q4m::Branches::zero(s);
    for (auto& p : ples) p->reset();
    kv_pool.release_pages(active_kv_pages);
    synced_kv_pt.clear();
    if (kv_pool.total_token_capacity() > 8192u) trim_empty_kv_slabs(1u, /*is_mtp=*/false);
    if (mtp.on) {
        mtp_pool.release_pages(mtp_kv_pages);
        synced_mtp_pt.clear();
        if (mtp_pool.total_token_capacity() > 8192u) trim_empty_kv_slabs(1u, /*is_mtp=*/true);
    }
    pos = 0;
    suffix.clear_session();
    token_history.clear();
    suffix_cursor = -1;
    suffix_from_sess = true;
    suffix_streak = 0;
    suffix_stale_steps = 0;
    mtp.pend = 0;
    mtp.commit = false;
    mtp.n_seen = mtp.n_high = 0;
    df.kv_len = 0;
    df.ring_valid_from = 0;
    df.pending_commit = 0;
    df.pending_pos = 0;
    df.n_seen = df.n_high = 0;
    df.suffix_pos = 0;
    df.suffix_len = 0;
    df.suffix_expect_anchor = -1;
    df.dyn.reset_cal();
    if (df.buf_seen_mask != nil && !df.seen_mask_set.empty()) {
        uint8_t* mask = static_cast<uint8_t*>([(id<MTLBuffer>)df.buf_seen_mask contents]);
        for (int tok : df.seen_mask_set) mask[tok] = 0u;
    }
    df.seen_mask_set.clear();
    df.seen_mask_sampler_id = 0;
    df.seen_mask_epoch = 0;
    df.seen_mask_synced_n = 0;
    dump.seq = 0;
    update_kv_cache_bytes();
}

// A call that throws after it started changing the state leaves it part-way: the GPU work it committed is done (run_chunk
// and run_pair wait for it as they unwind), so the model starts over from an empty sequence.
void Qwen4Model::Impl::fail_reset() {
    try {
        wait_mtp_step();
    } catch (...) {
    }
    reset_state();
}

// One forward call of M rows at position pos. verify (speculative verify, M <= kVerifyRows): the recurrent layers keep
// their state for the commit (Mtp::gv), the PLE marks its state, and the final mixer and LM head run on every row into
// mtp.vlogits / mtp.vargmax. With the MTP head loaded, the MTP layer then catches up on the rows whose next token this
// call made known (encode_mtp_sync), in the same command buffer.
void Qwen4Model::Impl::run_chunk(const int* tokens, uint32_t M, bool last, double* gpu_ms, bool verify,
                                 const std::function<void()>& before_commit, bool write_vlogits,
                                 float compact_margin, float compact_rp) {
    const auto tc0 = std::chrono::steady_clock::now();
    const uint32_t D = dims.D, HC = dims.HC;
    const bool dumping = !dump.dir.empty() && !verify;
    const size_t V = static_cast<size_t>(info.vocab_size), row_bytes = size_t(HC) * D * 4u;
    if (dumping) dump_alloc(M);
    embed.gather_f32(tokens, static_cast<int>(M), static_cast<float*>([(id<MTLBuffer>)e contents]));
    if (!verify) { mtp.note(tokens, M); df.note(tokens, M); }   // a verify's kept rows count after its acceptance
    // Decode and speculative verify (M <= kDecodeRows): the MoE (and for one row the branch too) adds its output into h
    // itself (the inject is the epilogue of its last dispatch). Outside the debug dump and the profile, the work goes out
    // in several command buffers, committed as soon as each is encoded so the GPU starts while the CPU encodes the rest;
    // the n-gram gather of a PLE layer runs after the layers before it are committed; and the CPU polls for the end
    // instead of sleeping (the wake-up after waitUntilCompleted cost ~0.5 ms per token). The model's buffers outlive every
    // command buffer, so they need no retain.
    // A verify call marks and prepares every PLE layer up front (before_commit may rewrite its last token's n-gram rows).
    // A prefill chunk (M > kDecodeRows) also goes out in several command buffers (one every 2 layers), with the n-gram
    // rows of the PLE layers prepared just before the first of them, and each MoE output added into h by the next
    // layer's mix (encode_inject_mix).
    const bool small = M <= q4m::Branches::kDecodeRows;
    if (verify && M > q4m::Branches::kVerifyRows) throw std::logic_error("qwen4: a verify call takes at most kVerifyRows rows");
    const bool profiling = prof_on && (!verify || prof_verify);
    const bool dsplit = small && !dumping && !profiling, psplit = !small;
    const bool fast_verify = (dsplit || (verify && !dumping && !profiling));
    const bool prefill_split = psplit && !verify;
    if (verify) {
        for (auto& p : ples) p->mark();
        if (before_commit || !dsplit) {
            for (auto& p : ples) p->prepare(tokens, M);
        }
    } else if (!dsplit && !psplit) {
        for (auto& p : ples) p->prepare(tokens, M);
    }
    const bool late_ple = dsplit && !(verify && before_commit);   // run PLE gather after layer 0 is committed to the GPU
    bool ple_ready = !psplit || ples.empty() || verify;

    const bool serial_dec = (M <= 2u && !profiling);
    const MTLDispatchType enc_type = serial_dec ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent;
    auto new_cb = [&]() {
        return (id<MTLCommandBuffer>)(fast_verify ? ctx.new_unretained_command_buffer() : ctx.new_command_buffer());
    };
    // enc: the open encoder (nil once ended); committed: this chunk's command buffers committed so far, in order. If
    // anything below throws, the open encoder is ended and the committed command buffers are waited for (the caller
    // then resets the model: the state is part-way through the call).
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    std::vector<id<MTLCommandBuffer>> committed;
    auto end_enc = [&]() {
        [enc endEncoding];
        enc = nil;
    };
    bool first_commit = true;
    auto pre_commit = [&]() {   // before the first commit: the caller's last CPU-side inputs
        if (!first_commit) return;
        first_commit = false;
        if (before_commit) before_commit();
    };
    auto flush = [&]() {   // commit what is encoded and continue in a new command buffer
        end_enc();
        pre_commit();
        [cb commit];
        committed.push_back(cb);
        cb = new_cb();
        enc = [cb computeCommandEncoderWithDispatchType:enc_type];
    };
    // MOMETAL_QWEN4_PROFILE (debug): each stage in its own command buffer; cut(k) adds the GPU time since the last cut to
    // prof_ms[k] (printed by forward()).
    auto cut = [&](int k) {
        if (!profiling) return;
        end_enc();
        pre_commit();
        [cb commit];
        [cb waitUntilCompleted];
        MetalContext::check_command_buffer(cb, "qwen4 forward (profile)");
        const double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        prof_ms[k] += ms;
        if (gpu_ms != nullptr) *gpu_ms += ms;
        cb = new_cb();
        enc = [cb computeCommandEncoderWithDispatchType:enc_type];
    };
    OnUnwind unwind([&]() {
        if (enc != nil) end_enc();
        for (id<MTLCommandBuffer> c : committed) [c waitUntilCompleted];
    });
    const int throw_at = test_throw_layer();
    cb = new_cb();
    enc = [cb computeCommandEncoderWithDispatchType:enc_type];
    // Copies activation `kind` of layer li (M rows, as 32-bit words) into the dump buffer, then a barrier.
    auto dump_act = [&](size_t li, int kind, id src) {
        const int s = dumping ? dump.slot[li] : -1;
        if (s < 0) return;
        br.encode_copy_f32(enc, src, 0, dump.act, dump.offset(s, kind, M, dims),
                           static_cast<uint32_t>(dump.row_bytes(kind, dims) * M / 4u));
        q4m::barrier(enc);
    };
    uint32_t gdn_flush_keep = 0u;
    bool ple_flush = false;
    if (mtp.commit) {
        if (small) {
            // Fuse the previous verify's GDN tape replay directly into each recurrent layer's q4d_gdn_core dispatch
            // (zero extra ssm read/write pass), and run each PLE layer's keep right before its encode.
            gdn_flush_keep = mtp.keep;
            ple_flush = (mtp.keep < mtp.vM);
            mtp.commit = false;
        } else {
            encode_commit(enc);
            q4m::barrier(enc);
            cut(kProfCommit);
        }
    }
    // Commit deferred DFlash context rows before layer capture can overwrite df.buf_capture (e.g. on PLD rounds
    // that bypassed encode_df_draft_step).
    if (df.on && df.pending_commit > 0) {
        encode_df_context_commit(enc, 0u, static_cast<uint32_t>(df.pending_commit), static_cast<uint32_t>(df.pending_pos));
        df.kv_len = df.pending_pos + df.pending_commit;
        df.pending_commit = 0;
        q4m::barrier(enc);
        cut(kProfCommit);
    }
    // DFlash 2 hidden-state capture window for this chunk: all M rows during verify, or the overlap with the
    // sliding window [df.prefill_keep_from, pos + M) during prefill / 1-token forward.
    uint32_t df_cap_src0 = 0u, df_cap_n = 0u, df_cap_pos = static_cast<uint32_t>(pos);
    if (df.on) {
        if (verify) {
            df_cap_src0 = 0u;
            df_cap_n = M;
            df_cap_pos = static_cast<uint32_t>(pos);
        } else {
            const int keep0 = std::max(pos, df.prefill_keep_from);
            if (keep0 < pos + static_cast<int>(M)) {
                df_cap_src0 = static_cast<uint32_t>(keep0 - pos);
                df_cap_n = static_cast<uint32_t>(pos + static_cast<int>(M) - keep0);
                df_cap_pos = static_cast<uint32_t>(keep0);
            }
        }
    }
    hc.encode_tile(enc, e, h, M);
    q4m::barrier(enc);
    cut(kProfTile);
    bool inject_pending = false;   // the last MoE output (y) is not yet in h
    auto flush_inject = [&]() {
        if (!inject_pending) return;
        hc.encode_inject(enc, h, y, inject, M);
        q4m::barrier(enc);
        inject_pending = false;
    };
    const uint32_t h_elems = M * HC * D;
    for (size_t si = 0; si < exec_steps.size(); ++si) {
        const ExecStep& st = exec_steps[si];
        const size_t li = st.layer_idx;
        const Layer& L = layers[li];
        if (prefill_split && !profiling && (si == 1u || (si > 1u && si % 2u == 0u))) flush();
        if (st.save_anchor || st.workspace_entry || st.cross_mixer) flush_inject();
        if (st.save_anchor) {
            br.encode_copy_f32(enc, h, 0, h_anchor, 0, h_elems);
            q4m::barrier(enc);
        }
        if (st.workspace_entry) loop.encode_workspace_entry(enc, st.pass, h_anchor, h_sprev, h, M, /*precompute_mixers=*/true, 0u);
        if (st.cross_mixer) loop.encode_mixer(enc, st.pass, static_cast<int>(li), h, h_sprev, M, /*z_precomputed=*/true, 0u);
        if (st.save_anchor || st.workspace_entry || st.cross_mixer) cut(kProfLoop);
        if (L.ple >= 0 && !ple_ready) {
            for (auto& p : ples) p->prepare(tokens, M);
            ple_ready = true;
        }
        if (L.ple >= 0) {   // h += ple(h)
            if (late_ple) {
                flush();
                ples[static_cast<size_t>(L.ple)]->prepare(tokens, M);
            }
            flush_inject();
            if (ple_flush) ples[static_cast<size_t>(L.ple)]->encode_keep(enc);
            ples[static_cast<size_t>(L.ple)]->encode(enc, h, M);
            q4m::barrier(enc);
            cut(kProfPle);
        }
        if (inject_pending) hc.encode_inject_mix(enc, L.attn_hc, h, y, x, inject, M);
        else                hc.encode_mix(enc, L.attn_hc, h, x, inject, M);
        inject_pending = false;
        q4m::barrier(enc);
        cut(kProfMix);
        if (st.is_final_pass) dump_act(li, 1, x);
        if (df.on && df_cap_n > 0u && li > 0u) {
            const bool cap_prev = (loop.active() && static_cast<int>(li) == loop.config().core_start)
                                      ? (st.pass == 0)
                                      : st.is_final_pass;
            if (cap_prev) {
                const int df_slot = df.engine->target_capture_slot(static_cast<int>(li) - 1);
                if (df_slot >= 0) encode_df_capture(enc, x, df_cap_src0, 0u, df_cap_n, static_cast<uint32_t>(df_slot));
            }
        }
        if (static_cast<int>(li) == throw_at) throw std::runtime_error("qwen4: test failure at layer " + std::to_string(li));
        const bool br_edit = edit.has_branch(li);
        const bool br_inj = (M <= q4m::Branches::kDecodeRows) && !br_edit;
        if (L.attn) {
            const q4m::KvCache& kc = kv[static_cast<size_t>(st.state)];
            if (!ctx.supports_residency_set()) use_kv_slab_resources(enc, kc, kv_pool.num_slabs(), true);
            br.encode_attn(enc, L.at, kc, x, y, M, static_cast<uint32_t>(pos), br_inj ? h : nil,
                           br_inj ? inject : nil, buf_kv_pt);
        } else {
            q4m::GdnVerify* gv_ptr = (verify || gdn_flush_keep > 0u) ? &mtp.gv[static_cast<size_t>(st.state)] : nullptr;
            br.encode_gdn(enc, L.gdn, gdn[static_cast<size_t>(st.state)], x, y, M, br_inj ? h : nil, br_inj ? inject : nil,
                          verify ? gv_ptr : nullptr, gdn_flush_keep, gdn_flush_keep ? gv_ptr : nullptr);
        }
        q4m::barrier(enc);
        if (br_edit) {
            encode_edit(enc, edit.br_slot[li], edit.br_s[li], y, nil, nil, M);
            q4m::barrier(enc);
        }
        cut(L.attn ? kProfAttn : kProfGdn);
        if (st.is_final_pass) dump_act(li, 2, y);
        if (!br_inj) {   // M >= 4 (or runtime branch edit): inject y and run mlp_hc mix
            hc.encode_inject_mix(enc, L.mlp_hc, h, y, x, inject, M);
        } else {
            hc.encode_mix(enc, L.mlp_hc, h, x, inject, M);
        }
        q4m::barrier(enc);
        cut(kProfMix);
        if (st.is_final_pass) dump_act(li, 3, x);
        const bool need_h_now = st.save_s0 || st.save_sprev || st.apply_loop_cd;
        const bool mlp_edit = edit.has_moe(li);
        if (small && moe.encode_inject(enc, L.moe, x, y, h, inject, M)) {   // the MoE adds its output into h
            q4m::barrier(enc);
            if (mlp_edit) {
                encode_edit(enc, edit.mlp_slot[li], edit.mlp_s[li], y, h, inject, M);
                q4m::barrier(enc);
            }
            cut(kProfMoe);
            if (st.is_final_pass) dump_act(li, 4, y);
        } else {
            moe.encode(enc, L.moe, x, y, M);
            q4m::barrier(enc);
            if (mlp_edit) {
                encode_edit(enc, edit.mlp_slot[li], edit.mlp_s[li], y, nil, nil, M);
                q4m::barrier(enc);
            }
            cut(kProfMoe);
            if (st.is_final_pass) dump_act(li, 4, y);
            if (psplit && !need_h_now && (!dumping || dump.slot[li] < 0)) {   // prefill: left to the next layer's mix
                inject_pending = true;
            } else {
                hc.encode_inject(enc, h, y, inject, M);
                q4m::barrier(enc);
                cut(kProfInject);
            }
        }
        if (st.save_s0) {
            br.encode_copy_f32(enc, h, 0, h_s0, 0, h_elems);
            q4m::barrier(enc);
        }
        if (st.save_sprev) {
            br.encode_copy_f32(enc, h, 0, h_sprev, 0, h_elems);
            q4m::barrier(enc);
        }
        if (st.apply_loop_cd) {
            const q4m::LoopConfig& lc = loop.config();
            id ref_buf = (lc.num_passes == 2 || lc.loop_cd_ref == "prev") ? h_sprev : h_s0;
            loop.encode_loop_cd(enc, h, ref_buf, h, M);
        }
        if (st.save_s0 || st.save_sprev || st.apply_loop_cd) cut(kProfLoop);
        if (st.is_final_pass) dump_act(li, 0, h);
        const size_t next_si = si + 1u;
        if (fast_verify && ((dsplit && verify && before_commit && next_si == 2u) || (next_si < exec_steps.size() && next_si % 20u == 0u))) flush();
    }
    flush_inject();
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
    if (verify) {   // every row: the final mixer and the LM head
        hc.encode_final(enc, final_hc, h, x, M);
        q4m::barrier(enc);
        if (df.on && df_cap_n > 0u) {
            const int df_slot = df.engine->target_capture_slot(static_cast<int>(layers.size()) - 1);
            if (df_slot >= 0) encode_df_capture(enc, x, df_cap_src0, 0u, df_cap_n, static_cast<uint32_t>(df_slot));
        }
        const bool do_compact = write_vlogits && compact_margin > 0.0f && mtp.p_vc_clear != nil && mtp.p_vc_scan != nil;
        if (do_compact) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)mtp.p_vc_clear];
            [enc setBuffer:(id<MTLBuffer>)mtp.vcnt offset:0 atIndex:0];
            [enc setBytes:&M length:sizeof(M) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        br.encode_head_argmax_rows(enc, lm_head, x, mtp.vlogits, mtp.vargmax, M, write_vlogits);
        if (do_compact) {
            q4m::barrier(enc);
            const q4m::VCompactParams vcp{static_cast<uint32_t>(V), Impl::Mtp::kMaxVerifyCands, compact_margin, compact_rp};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)mtp.p_vc_scan];
            bind_buffers(enc, {mtp.vlogits, mtp.vargmax, mtp.vcands, mtp.vcnt});
            [enc setBytes:&vcp length:sizeof(vcp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(128, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    } else {
        const int df_last_slot = (df.on && df_cap_n > 0u)
                                     ? df.engine->target_capture_slot(static_cast<int>(layers.size()) - 1)
                                     : -1;
        if (df_last_slot >= 0) {
            hc.encode_final(enc, final_hc, h, x, M);
            q4m::barrier(enc);
            encode_df_capture(enc, x, df_cap_src0, 0u, df_cap_n, static_cast<uint32_t>(df_last_slot));
            if (last) br.encode_head_argmax(enc, lm_head, x, size_t(M - 1u) * D * 2u, logits, argmax, 0, 0, skip_logits_next);
        } else if (last) {   // the final mixer on the last row, then the LM head (no final norm)
            id hl = h;
            if (M > 1u) {
                br.encode_copy_f32(enc, h, size_t(M - 1u) * HC * D * 4u, h_last, 0, HC * D);
                q4m::barrier(enc);
                hl = h_last;
            }
            hc.encode_final(enc, final_hc, hl, x, 1u);
            q4m::barrier(enc);
            br.encode_head_argmax(enc, lm_head, x, 0, logits, argmax, 0, 0, skip_logits_next);
        }
    }
    if (mtp.on) {
        if (profiling) {
            cut(kProfHead);
        } else if (serial_dec) {
            // Overlap independent MTP stages (copy+embed, rms_e+rms_h, fc_e+fc_h) in a concurrent encoder.
            end_enc();
            enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        } else {
            q4m::barrier(enc);
        }
        encode_mtp_sync(enc, tokens, M, static_cast<uint32_t>(pos), last, verify, h);
    } else if (df.on && !verify && df_cap_n > 0u) {
        if (profiling) {
            cut(kProfHead);
        } else if (serial_dec) {
            end_enc();
            enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        } else {
            q4m::barrier(enc);
        }
        encode_df_context_commit(enc, 0u, df_cap_n, df_cap_pos);
        df.kv_len = static_cast<int>(df_cap_pos + df_cap_n);
    }
    end_enc();
    pre_commit();
    enc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
    [cb commit];
    committed.push_back(cb);
    if (dsplit || verify) {
        // Busy-wait: a sleep (waitUntilCompleted, or sleeping through most of the expected wait) wakes up late by about 0.5
        // ms per step or more, so this core stays busy while the GPU runs the step.
        while (cb.status < MTLCommandBufferStatusCompleted) {}
    } else {
        [cb waitUntilCompleted];
    }
    for (id<MTLCommandBuffer> c : committed) MetalContext::check_command_buffer(c, "qwen4 forward");
    if (gpu_ms != nullptr) {
        if (fast_verify) {   // decode / verify: the span from the first start to the last end
            *gpu_ms += (cb.GPUEndTime - committed.front().GPUStartTime) * 1000.0;
        } else {        // prefill: the sum of the command buffers' GPU times
            for (id<MTLCommandBuffer> c : committed) *gpu_ms += (c.GPUEndTime - c.GPUStartTime) * 1000.0;
        }
    }
    if (profiling) prof_ms[(mtp.on || (df.on && !verify && df_cap_n > 0u)) ? kProfMtp : kProfHead] += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    mtp_after(last, verify);
    if (dumping) dump_files(tokens, M);
}

// ------------------------------------------------------------------------------------------------ paged KV pool & snapshots
bool Qwen4Model::Impl::alloc_kv_slab(uint32_t slab_idx, uint32_t num_pages, bool is_mtp) {
    if (slab_idx >= RadixKvPool::MAX_SLABS || num_pages == 0u) return false;
    const size_t elem_div = (bd.kv_bits == 16u) ? 1ull : ((bd.kv_bits == 8u) ? 2ull : 4ull);
    const size_t slab_kv_sz = (static_cast<size_t>(num_pages) * RadixKvPool::PAGE_TOK * bd.Hkv * bd.Dh * sizeof(uint16_t)) / elem_div;
    const size_t slab_sb_sz = (bd.kv_bits < 16u)
        ? (static_cast<size_t>(num_pages) * RadixKvPool::PAGE_TOK * bd.Hkv * (bd.Dh / 64u) * 2u * sizeof(uint16_t))
        : 0ull;
    const bool need_bk = bd.qsa && (!is_mtp || mtp_has_qsa);
    const size_t slab_bk_sz = need_bk
        ? (static_cast<size_t>(num_pages) * (RadixKvPool::PAGE_TOK / bd.qsa_dims.compress) * bd.qsa_dims.ID * (bd.bkeys_f16 ? 2ull : 4ull))
        : 0ull;

    std::vector<q4m::KvCache*> targets;
    if (is_mtp) {
        targets.push_back(&mtp.kv);
    } else {
        targets.reserve(kv.size());
        for (q4m::KvCache& c : kv) targets.push_back(&c);
    }

    size_t cur = 0;
    try {
        for (; cur < targets.size(); ++cur) {
            q4m::KvCache& c = *targets[cur];
            c.k_slabs[slab_idx] = ctx.alloc_private(slab_kv_sz);
            c.v_slabs[slab_idx] = ctx.alloc_private(slab_kv_sz);
            c.slab_table.k_slab[slab_idx] = [(id<MTLBuffer>)c.k_slabs[slab_idx] gpuAddress];
            c.slab_table.v_slab[slab_idx] = [(id<MTLBuffer>)c.v_slabs[slab_idx] gpuAddress];
            if (slab_sb_sz > 0) {
                c.ks_slabs[slab_idx] = ctx.alloc_private(slab_sb_sz);
                c.vs_slabs[slab_idx] = ctx.alloc_private(slab_sb_sz);
                c.slab_table.ks_slab[slab_idx] = [(id<MTLBuffer>)c.ks_slabs[slab_idx] gpuAddress];
                c.slab_table.vs_slab[slab_idx] = [(id<MTLBuffer>)c.vs_slabs[slab_idx] gpuAddress];
            } else {
                c.ks_slabs[slab_idx] = nil;
                c.vs_slabs[slab_idx] = nil;
                c.slab_table.ks_slab[slab_idx] = 0ull;
                c.slab_table.vs_slab[slab_idx] = 0ull;
            }
            if (slab_bk_sz > 0) {
                c.bk_slabs[slab_idx] = ctx.alloc_private(slab_bk_sz);
                c.slab_table.bk_slab[slab_idx] = [(id<MTLBuffer>)c.bk_slabs[slab_idx] gpuAddress];
            } else {
                c.bk_slabs[slab_idx] = nil;
                c.slab_table.bk_slab[slab_idx] = 0ull;
            }
            std::memcpy([(id<MTLBuffer>)c.buf_slab_table contents], &c.slab_table, sizeof(q4m::Q4KvSlabTableHost));
        }
        if (ctx.supports_residency_set()) {
            std::vector<id> slab_allocs;
            slab_allocs.reserve(targets.size() * 5u);
            for (const q4m::KvCache* cp : targets) {
                if (cp->k_slabs[slab_idx] != nil) slab_allocs.push_back(cp->k_slabs[slab_idx]);
                if (cp->v_slabs[slab_idx] != nil) slab_allocs.push_back(cp->v_slabs[slab_idx]);
                if (cp->ks_slabs[slab_idx] != nil) slab_allocs.push_back(cp->ks_slabs[slab_idx]);
                if (cp->vs_slabs[slab_idx] != nil) slab_allocs.push_back(cp->vs_slabs[slab_idx]);
                if (cp->bk_slabs[slab_idx] != nil) slab_allocs.push_back(cp->bk_slabs[slab_idx]);
            }
            if (!slab_allocs.empty()) {
                ctx.add_resident_allocations(slab_allocs, /*commit_now=*/true);
                resident_slab_bufs.insert(resident_slab_bufs.end(), slab_allocs.begin(), slab_allocs.end());
            }
        }
        return true;
    } catch (...) {
        const size_t limit = std::min(cur + 1u, targets.size());
        for (size_t j = 0; j < limit; ++j) {
            q4m::KvCache& c = *targets[j];
            c.k_slabs[slab_idx] = nil;
            c.v_slabs[slab_idx] = nil;
            c.ks_slabs[slab_idx] = nil;
            c.vs_slabs[slab_idx] = nil;
            c.bk_slabs[slab_idx] = nil;
            c.slab_table.k_slab[slab_idx] = 0ull;
            c.slab_table.v_slab[slab_idx] = 0ull;
            c.slab_table.ks_slab[slab_idx] = 0ull;
            c.slab_table.vs_slab[slab_idx] = 0ull;
            c.slab_table.bk_slab[slab_idx] = 0ull;
            if (c.buf_slab_table != nil)
                std::memcpy([(id<MTLBuffer>)c.buf_slab_table contents], &c.slab_table, sizeof(q4m::Q4KvSlabTableHost));
        }
        return false;
    }
}

void Qwen4Model::Impl::trim_empty_kv_slabs(uint32_t min_keep_slabs, bool is_mtp) {
    RadixKvPool& pool = is_mtp ? mtp_pool : kv_pool;
    const uint32_t old_slabs = pool.num_slabs();
    const uint32_t new_slabs = pool.trim_trailing_empty_slabs(min_keep_slabs);
    if (new_slabs >= old_slabs) return;

    std::vector<q4m::KvCache*> targets;
    if (is_mtp) targets.push_back(&mtp.kv);
    else for (q4m::KvCache& c : kv) targets.push_back(&c);

    std::vector<id> dead_allocs;
    for (q4m::KvCache* cp : targets) {
        q4m::KvCache& c = *cp;
        for (uint32_t s = new_slabs; s < old_slabs; ++s) {
            for (id b : {c.k_slabs[s], c.v_slabs[s], c.ks_slabs[s], c.vs_slabs[s], c.bk_slabs[s]})
                if (b != nil) dead_allocs.push_back(b);
            c.k_slabs[s] = c.v_slabs[s] = c.ks_slabs[s] = c.vs_slabs[s] = c.bk_slabs[s] = nil;
            c.slab_table.k_slab[s] = c.slab_table.v_slab[s] = c.slab_table.ks_slab[s] = c.slab_table.vs_slab[s] = c.slab_table.bk_slab[s] = 0ull;
        }
        std::memcpy([(id<MTLBuffer>)c.buf_slab_table contents], &c.slab_table, sizeof(q4m::Q4KvSlabTableHost));
    }
    if (ctx.supports_residency_set() && !dead_allocs.empty()) {
        ctx.remove_resident_allocations(dead_allocs, /*commit_now=*/true);
        std::unordered_set<const void*> dead_ptrs;
        dead_ptrs.reserve(dead_allocs.size());
        for (id b : dead_allocs) dead_ptrs.insert((__bridge const void*)b);
        resident_slab_bufs.erase(
            std::remove_if(resident_slab_bufs.begin(), resident_slab_bufs.end(),
                           [&](id b) { return dead_ptrs.count((__bridge const void*)b) != 0u; }),
            resident_slab_bufs.end());
    }
    update_kv_cache_bytes();
}

void Qwen4Model::Impl::sync_page_table_gpu(bool is_mtp, size_t dirty_from) {
    id pt_buf = is_mtp ? buf_mtp_pt : buf_kv_pt;
    if (pt_buf == nil) return;
    const RadixKvPool& pool = is_mtp ? mtp_pool : kv_pool;
    const std::vector<uint32_t>& pages = is_mtp ? mtp_kv_pages : active_kv_pages;
    std::vector<uint32_t>& synced = is_mtp ? synced_mtp_pt : synced_kv_pt;
    const size_t n = pages.size();
    if (n == 0u) {
        synced.clear();
        return;
    }
    uint32_t* pt = reinterpret_cast<uint32_t*>([(id<MTLBuffer>)pt_buf contents]);
    if (synced.size() > n) synced.resize(n);
    const size_t start = std::min(dirty_from, synced.size());
    const size_t old_sz = synced.size();
    if (old_sz < n) synced.resize(n, RadixKvPool::INVALID_PAGE);
    for (size_t p = start; p < n; ++p) {
        const uint32_t pid = pool.packed_id(pages[p]);
        if (p >= old_sz || synced[p] != pid) {
            pt[p] = pid;
            synced[p] = pid;
        }
    }
}

void Qwen4Model::Impl::use_kv_slab_resources(id enc_id, const q4m::KvCache& c, uint32_t num_slabs, bool write) const {
    if (ctx.supports_residency_set()) return;
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)enc_id;
    const MTLResourceUsage u = write ? (MTLResourceUsageRead | MTLResourceUsageWrite) : MTLResourceUsageRead;
    __unsafe_unretained id<MTLResource> res[RadixKvPool::MAX_SLABS * 5u];
    NSUInteger n = 0;
    for (uint32_t s = 0; s < num_slabs; ++s) {
        if (c.k_slabs[s] != nil) res[n++] = (id<MTLBuffer>)c.k_slabs[s];
        if (c.v_slabs[s] != nil) res[n++] = (id<MTLBuffer>)c.v_slabs[s];
        if (c.ks_slabs[s] != nil) res[n++] = (id<MTLBuffer>)c.ks_slabs[s];
        if (c.vs_slabs[s] != nil) res[n++] = (id<MTLBuffer>)c.vs_slabs[s];
        if (c.bk_slabs[s] != nil) res[n++] = (id<MTLBuffer>)c.bk_slabs[s];
    }
    if (n > 0) [enc useResources:res count:n usage:u];
}

bool Qwen4Model::Impl::evict_lru_ram_snapshot_for_kv(bool is_mtp) {
    const RadixKvPool& pool = is_mtp ? mtp_pool : kv_pool;
    auto has_exclusive_page = [&](const RamSnapshot& s) -> bool {
        const auto& slots = is_mtp ? s.mtp_page_slots : s.page_slots;
        for (uint32_t slot : slots)
            if (slot < pool.total_pages() && pool.page(slot).refcnt == 1u) return true;
        return false;
    };
    size_t victim = ram_snapshots.size();
    bool victim_reclaimable = false;
    for (size_t i = 0; i < ram_snapshots.size(); ++i) {
        const auto& s = ram_snapshots[i];
        if (!s.valid) continue;
        const bool excl = has_exclusive_page(s);
        if (victim == ram_snapshots.size() || (excl != victim_reclaimable && excl) ||
            (excl == victim_reclaimable &&
             (s.pin_priority < ram_snapshots[victim].pin_priority ||
              (s.pin_priority == ram_snapshots[victim].pin_priority && s.last_used_seq < ram_snapshots[victim].last_used_seq)))) {
            victim = i;
            victim_reclaimable = excl;
        }
    }
    if (victim == ram_snapshots.size()) return false;
    if (ram_snapshots[victim].save_cb != nil) {
        [(id<MTLCommandBuffer>)ram_snapshots[victim].save_cb waitUntilCompleted];
        ram_snapshots[victim].save_cb = nil;
    }
    mi::state_bank::discard_and_release_buffer(ram_snapshots[victim].state_buf);
    kv_pool.release_pages(ram_snapshots[victim].page_slots);
    mtp_pool.release_pages(ram_snapshots[victim].mtp_page_slots);
    ram_snapshots[victim].valid = false;
    return true;
}

void Qwen4Model::Impl::prepare_kv_write(int start_pos, int n_tokens, bool is_mtp) {
    if (n_tokens <= 0) return;
    if (!is_mtp && kv.empty()) return;
    if (is_mtp && !mtp.on) return;
    if (start_pos < 0 || start_pos + n_tokens > ctx_limit)
        throw std::runtime_error("qwen4: sequence length exceeds max_seq_len (" + std::to_string(ctx_limit) + ")");
    RadixKvPool& pool = is_mtp ? mtp_pool : kv_pool;
    std::vector<uint32_t>& pages = is_mtp ? mtp_kv_pages : active_kv_pages;
    const int needed = start_pos + n_tokens;
    const uint32_t first_p = static_cast<uint32_t>(start_pos) >> RadixKvPool::PAGE_SHIFT;
    const uint32_t last_p = static_cast<uint32_t>(needed - 1) >> RadixKvPool::PAGE_SHIFT;
    const uint32_t range_pages = (last_p >= first_p) ? (last_p - first_p + 1u) : 0u;
    const uint32_t cap_limit = static_cast<uint32_t>(ctx_limit);
    while (pool.total_token_capacity() >= cap_limit && pool.free_pages() < range_pages) {
        if (!evict_lru_ram_snapshot_for_kv(is_mtp)) break;
    }

    std::vector<RadixKvPool::CowCopyOp> cow_ops;
    auto try_ensure = [&](bool allow_over_cap) -> bool {
        cow_ops.clear();
        auto slab_cb = [this, is_mtp, allow_over_cap, cap_limit, &pool](uint32_t s_idx, uint32_t n_pages) -> bool {
            if (!allow_over_cap && pool.total_token_capacity() >= cap_limit &&
                pool.total_token_capacity() + n_pages * RadixKvPool::PAGE_TOK > cap_limit)
                return false;
            return alloc_kv_slab(s_idx, n_pages, is_mtp);
        };
        return pool.ensure_writable_range(pages, start_pos, n_tokens, cow_ops, slab_cb);
    };

    bool ok = try_ensure(/*allow_over_cap=*/false);
    while (!ok && evict_lru_ram_snapshot_for_kv(is_mtp)) ok = try_ensure(/*allow_over_cap=*/false);
    if (!ok) ok = try_ensure(/*allow_over_cap=*/true);
    if (!ok) throw std::runtime_error("qwen4: paged COW Radix KV pool exhausted (needed=" + std::to_string(needed) + ")");

    sync_page_table_gpu(is_mtp, static_cast<size_t>(first_p));
    update_kv_cache_bytes();

    if (!cow_ops.empty()) {
        struct CowGuard {
            Impl* self;
            RadixKvPool* pool;
            std::vector<uint32_t>* pages;
            std::vector<RadixKvPool::CowCopyOp>& ops;
            bool is_mtp;
            bool committed = false;
            ~CowGuard() {
                if (!committed && !ops.empty()) {
                    pool->rollback_cow_ops(*pages, ops);
                    self->sync_page_table_gpu(is_mtp);
                }
            }
        } guard{this, &pool, &pages, cow_ops, is_mtp, false};
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            const bool copy_bk = bd.qsa && (!is_mtp || mtp_has_qsa);
            for (const auto& op : cow_ops) {
                if (op.valid_tokens == 0u) continue;
                if (is_mtp) {
                    use_kv_slab_resources(enc, mtp.kv, pool.num_slabs(), true);
                    br.encode_kv_copy_page(enc, mtp.kv, op.src_packed_id, op.dst_packed_id, op.valid_tokens, copy_bk);
                } else {
                    for (const q4m::KvCache& c : kv) {
                        use_kv_slab_resources(enc, c, pool.num_slabs(), true);
                        br.encode_kv_copy_page(enc, c, op.src_packed_id, op.dst_packed_id, op.valid_tokens, copy_bk);
                    }
                }
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            MetalContext::check_command_buffer(cb, "qwen4 COW page copy");
        }
        pool.finish_cow_ops(cow_ops);
        guard.committed = true;
    }
}

void Qwen4Model::Impl::flush_pending_commit() {
    wait_mtp_step();
    if (!mtp.commit) return;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encode_commit(enc);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        MetalContext::check_command_buffer(cb, "qwen4 MTP commit flush");
    }
}

void Qwen4Model::Impl::update_kv_cache_bytes() {
    const uint32_t main_cap = kv_pool.total_token_capacity();
    const uint32_t mtp_cap = mtp.on ? mtp_pool.total_token_capacity() : 0u;
    size_t df_kv = 0;
    if (df.on && df.engine) {
        const DFlashConfig& c = df.engine->config();
        df_kv = 2ull * static_cast<size_t>(c.num_layers) * static_cast<size_t>(c.num_kv_heads) *
                static_cast<size_t>(c.sliding_window) * static_cast<size_t>(c.head_dim) * sizeof(uint16_t);
    }
    info.kv_cache_bytes = kv.size() * q4m::Branches::kv_bytes(bd, main_cap) +
                          (mtp.on ? q4m::Branches::kv_bytes(bd, mtp_cap) : 0u) + df_kv + gdn_state_bytes;
}

void Qwen4Model::Impl::copy_ring_tails_out(uint32_t n_pos, std::vector<float>& out) const {
    out.clear();
    if (!bd.qsa || n_pos == 0u) return;
    const uint32_t cr = bd.qsa_dims.compress, id_dim = bd.qsa_dims.ID, mask = br.qsa().ring_mask();
    const uint32_t tail_n = std::min(n_pos, cr);
    const uint32_t t0 = n_pos - tail_n;
    const size_t n_layers_qsa = kv.size() + (mtp.on && mtp_has_qsa ? 1u : 0u);
    out.resize(n_layers_qsa * tail_n * id_dim);
    float* dst = out.data();
    auto grab = [&](const q4m::KvCache& c) {
        const float* ring = static_cast<const float*>([(id<MTLBuffer>)c.idx.ring contents]);
        for (uint32_t r = 0; r < tail_n; ++r) {
            const uint32_t row = (t0 + r) & mask;
            std::memcpy(dst, ring + size_t(row) * id_dim, size_t(id_dim) * sizeof(float));
            dst += id_dim;
        }
    };
    for (const q4m::KvCache& c : kv) grab(c);
    if (mtp.on && mtp_has_qsa) grab(mtp.kv);
}

void Qwen4Model::Impl::copy_ring_tails_in(uint32_t n_pos, const float* src) {
    if (!bd.qsa || n_pos == 0u || src == nullptr) return;
    const uint32_t cr = bd.qsa_dims.compress, id_dim = bd.qsa_dims.ID, mask = br.qsa().ring_mask();
    const uint32_t tail_n = std::min(n_pos, cr);
    const uint32_t t0 = n_pos - tail_n;
    auto put = [&](q4m::KvCache& c) {
        float* ring = static_cast<float*>([(id<MTLBuffer>)c.idx.ring contents]);
        for (uint32_t r = 0; r < tail_n; ++r) {
            const uint32_t row = (t0 + r) & mask;
            std::memcpy(ring + size_t(row) * id_dim, src, size_t(id_dim) * sizeof(float));
            src += id_dim;
        }
    };
    for (q4m::KvCache& c : kv) put(c);
    if (mtp.on && mtp_has_qsa) put(mtp.kv);
}

void Qwen4Model::Impl::rebuild_suffix_from_history() {
    suffix.clear_session();
    if (!token_history.empty()) suffix.push_session_tokens(token_history.data(), token_history.size());
    suffix_cursor = -1;
    suffix_from_sess = true;
    suffix_streak = 0;
    suffix_stale_steps = 0;
    suffix_compact_epoch = suffix.compact_epoch();
    df.suffix_pos = 0;
    df.suffix_len = 0;
    df.suffix_expect_anchor = -1;
    df.dyn.reset_cal();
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
    // argmax: every row of the call's chunk (up to three chunks with the ANE); logits: the kept rows, then one row for the others.
    const size_t arg_rows = std::max<size_t>(M, size_t(dims.max_rows) * (ane ? (ane->has_out() ? 3u : 2u) : 1u));
    const size_t V = static_cast<size_t>(info.vocab_size);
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
// activations. The ANE runs every layer's input projections (including QSA index_qk_proj on attention layers) and fused
// shared_expert MLP (overlapping GPU routed-only MoE); the GPU runs the rest, one command buffer per chunk and layer.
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
    id h_anchors[2] = {h_anchor, h_anchor1}, h_sprevs[2] = {h_sprev, h_sprev1}, h_s0s[2] = {h_s0, h_s01};
    const uint32_t VD = bd.Hv * bd.Dv, C = bd.C(), QD = bd.Hq * bd.Dh, KVD = bd.Hkv * bd.Dh;
    if (dumping) dump_alloc(MA + MB);
    for (int c = 0; c < 2; ++c) embed.gather_f32(tk[c], static_cast<int>(Mc[c]), static_cast<float*>([(id<MTLBuffer>)es[c] contents]));
    mtp.note(tokens, MA + MB);
    df.note(tokens, MA + MB);

    uint64_t ane_wait[2] = {0, 0};
    std::vector<id<MTLCommandBuffer>> cbs;
    const bool has_sh = A.has_sh();
    const uint32_t idx_dim = (bd.qsa_dims.IH + 1u) * bd.qsa_dims.ID;
    const bool has_idx = bd.qsa && A.plane_channels(q4m::AneProj::OUT_ATTN) == 2u * QD + 2u * KVD + idx_dim;
    size_t committed = 0, release = 0;
    for (size_t si = 0; si < exec_steps.size(); ++si)
        if (layers[exec_steps[si].layer_idx].ple >= 0) release = std::max(release, 2 * si);
    auto commit = [&](id<MTLCommandBuffer> cb) {
        cbs.push_back(cb);
        if (cbs.size() <= release) return;
        for (; committed < cbs.size(); ++committed) [cbs[committed] commit];
    };
    // The open encoder (nil once ended). If anything below throws, it is ended, the committed command buffers are waited
    // for (they only wait on ANE work whose input an earlier committed one signals), and the ANE work queued by the
    // uncommitted ones is released and run out (AneProj::abandon), so nothing of this call is left in flight; the caller
    // then resets the model.
    id<MTLComputeCommandEncoder> open = nil;
    auto new_enc = [&](id<MTLCommandBuffer> cb) {
        open = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        return open;
    };
    auto end_enc = [&]() {
        [open endEncoding];
        open = nil;
    };
    OnUnwind unwind([&]() {
        if (open != nil) end_enc();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
        for (size_t i = 0; i < committed; ++i) {
            while (cbs[i].status != MTLCommandBufferStatusCompleted && cbs[i].status != MTLCommandBufferStatusError &&
                   std::chrono::steady_clock::now() < deadline)
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            if (cbs[i].status != MTLCommandBufferStatusCompleted && cbs[i].status != MTLCommandBufferStatusError) A.release_waits();
            [cbs[i] waitUntilCompleted];
        }
        A.abandon();
    });
    const int throw_at = test_throw_layer();
    // Chunk c's half [M, ch] -> plane [ch][token] in sub-blocks of R tokens; then the ANE pack runs once GPU signals.
    auto to_ane = [&](id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> enc, int c, id src, uint32_t ch,
                      q4m::AneProj::Plane plane, int L, q4m::AneProj::PackKind kind) {
        for (int b = 0; b < nsub[c]; ++b) {
            const uint32_t m0 = uint32_t(b) * R, rows = std::min(R, Mc[c] - m0);
            br.encode_transpose(enc, false, src, size_t(m0) * ch * 2u, ch, A.buffer(plane, c, b), 0,
                                A.stride(plane), rows, ch);
        }
        end_enc();
        const uint64_t g = A.next_gpu_value(c), a = A.next_ane_value(c);
        [cb encodeSignalEvent:(id<MTLSharedEvent>)A.gpu_event(c) value:g];
        A.submit(L, c, nsub[c], g, a, kind);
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
    // Channels [ch0, ch0 + n) of chunk c's output plane -> half rows [M, n] at dst_off.
    auto from_plane_h = [&](id<MTLComputeCommandEncoder> enc, int c, q4m::AneProj::Plane p, uint32_t ch0, uint32_t n, id dst,
                            size_t dst_off) {
        for (int b = 0; b < nsub[c]; ++b) {
            const uint32_t m0 = uint32_t(b) * R, rows = std::min(R, Mc[c] - m0);
            br.encode_transpose(enc, false, A.buffer(p, c, b), size_t(ch0) * A.stride(p) * 2u, A.stride(p), dst,
                                dst_off + size_t(m0) * n * 2u, n, n, rows);
        }
    };
    uint32_t df_cap_src0[2] = {0u, 0u}, df_cap_dst0[2] = {0u, 0u}, df_cap_n[2] = {0u, 0u};
    uint32_t df_total_cap = 0u, df_first_pos = 0u;
    if (df.on) {
        for (int c = 0; c < 2; ++c) {
            const int c0 = static_cast<int>(pc[c]), c1 = c0 + static_cast<int>(Mc[c]);
            const int keep0 = std::max(c0, df.prefill_keep_from);
            if (keep0 < c1) {
                if (df_total_cap == 0u) df_first_pos = static_cast<uint32_t>(keep0);
                df_cap_src0[c] = static_cast<uint32_t>(keep0 - c0);
                df_cap_dst0[c] = df_total_cap;
                df_cap_n[c] = static_cast<uint32_t>(c1 - keep0);
                df_total_cap += df_cap_n[c];
            }
        }
    }
    // ExecStep si's loop pre-hooks, PLE (if any) and attention mixer for chunk c: x = its input projections' input.
    auto mix = [&](id<MTLComputeCommandEncoder> enc, int c, size_t si, bool pending) {
        const ExecStep& st = exec_steps[si];
        const size_t li = st.layer_idx;
        const Layer& L = layers[li];
        if (st.save_anchor || st.workspace_entry || st.cross_mixer) {
            if (pending) {
                hc.encode_inject(enc, hs[c], ys[c], injs[c], Mc[c]);
                q4m::barrier(enc);
                pending = false;
            }
            const uint32_t h_elems = Mc[c] * HC * D;
            if (st.save_anchor) {
                br.encode_copy_f32(enc, hs[c], 0, h_anchors[c], 0, h_elems);
                q4m::barrier(enc);
            }
            if (st.workspace_entry)
                loop.encode_workspace_entry(enc, st.pass, h_anchors[c], h_sprevs[c], hs[c], Mc[c],
                                            /*precompute_mixers=*/true, static_cast<uint32_t>(c));
            if (st.cross_mixer)
                loop.encode_mixer(enc, st.pass, static_cast<int>(li), hs[c], h_sprevs[c], Mc[c],
                                  /*z_precomputed=*/true, static_cast<uint32_t>(c));
        }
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
        if (df.on && df_cap_n[c] > 0u && li > 0u) {
            const bool cap_prev = (loop.active() && static_cast<int>(li) == loop.config().core_start)
                                      ? (st.pass == 0)
                                      : st.is_final_pass;
            if (cap_prev) {
                const int df_slot = df.engine->target_capture_slot(static_cast<int>(li) - 1);
                if (df_slot >= 0) encode_df_capture(enc, xs[c], df_cap_src0[c], df_cap_dst0[c], df_cap_n[c], static_cast<uint32_t>(df_slot));
            }
        }
    };
    auto encode_branch_core = [&](id<MTLComputeCommandEncoder> enc, int c, const ExecStep& st) {
        const Layer& L = layers[st.layer_idx];
        if (L.attn) {
            from_plane(enc, c, q4m::AneProj::OUT_ATTN, 0, 2u * QD, br.proj_buf(true, 0));
            from_plane(enc, c, q4m::AneProj::OUT_ATTN, 2u * QD, KVD, br.proj_buf(true, 1));
            from_plane(enc, c, q4m::AneProj::OUT_ATTN, 2u * QD + KVD, KVD, br.proj_buf(true, 2));
            const bool idx_ready = has_idx && L.at.idx.proj.out != 0;
            if (idx_ready) {
                const bool sp = br.qsa().sparse(pc[c], Mc[c]);
                if (sp) from_plane(enc, c, q4m::AneProj::OUT_ATTN, 2u * QD + 2u * KVD, idx_dim, br.qsa().proj());
                else    from_plane(enc, c, q4m::AneProj::OUT_ATTN, 2u * QD + 2u * KVD + bd.qsa_dims.IH * bd.qsa_dims.ID,
                                   bd.qsa_dims.ID, br.qsa().proj());
            }
            q4m::barrier(enc);
            const q4m::KvCache& kc = kv[static_cast<size_t>(st.state)];
            if (!ctx.supports_residency_set()) use_kv_slab_resources(enc, kc, kv_pool.num_slabs(), true);
            br.encode_attn_core(enc, L.at, kc, xs[c], Mc[c], pc[c], false, idx_ready, buf_kv_pt);
        } else {
            from_plane(enc, c, q4m::AneProj::OUT_GDN, 0, C, br.proj_buf(false, 0));
            from_plane(enc, c, q4m::AneProj::OUT_GDN, C, VD, br.proj_buf(false, 1));
            q4m::barrier(enc);
            br.encode_gdn_core(enc, L.gdn, gdn[static_cast<size_t>(st.state)], xs[c], Mc[c], /*z_ready=*/true);
        }
    };

    {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
        for (int c = 0; c < 2; ++c) {
            id<MTLComputeCommandEncoder> enc = new_enc(cb);
            if (c == 0 && mtp.commit) {   // the last verify call's kept rows, before anything reads the recurrent or PLE state
                encode_commit(enc);
                q4m::barrier(enc);
            }
            hc.encode_tile(enc, es[c], hs[c], Mc[c]);
            q4m::barrier(enc);
            mix(enc, c, 0, false);
            to_ane(cb, enc, c, xs[c], D, q4m::AneProj::IN_X, static_cast<int>(exec_steps[0].layer_idx), q4m::AneProj::PACK_IN);
        }
        commit(cb);
    }
    for (size_t si = 0; si < exec_steps.size(); ++si) {
        const ExecStep& st = exec_steps[si];
        const size_t li = st.layer_idx;
        const Layer& L = layers[li];
        for (int c = 0; c < 2; ++c) {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
            [cb encodeWaitForEvent:(id<MTLSharedEvent>)A.ane_event(c) value:ane_wait[c]];
            id<MTLComputeCommandEncoder> enc = new_enc(cb);
            if (c == 1 && static_cast<int>(li) == throw_at)
                throw std::runtime_error("qwen4: test failure at layer " + std::to_string(li));
            encode_branch_core(enc, c, st);
            br.encode_linear(enc, L.attn ? L.at.o : L.gdn.out, br.core_out(), 0, ys[c], 0, Mc[c]);
            q4m::barrier(enc);
            if (edit.has_branch(li)) {
                encode_edit(enc, edit.br_slot[li], edit.br_s[li], ys[c], nil, nil, Mc[c]);
                q4m::barrier(enc);
            }
            hc.encode_inject_mix(enc, L.mlp_hc, hs[c], ys[c], xs[c], injs[c], Mc[c]);   // h += inject y, then the mixer
            q4m::barrier(enc);
            if (has_sh && Mc[c] >= q4m::Moe::kRoutedMinRows) {
                to_ane(cb, enc, c, xs[c], D, q4m::AneProj::IN_X, static_cast<int>(li), q4m::AneProj::PACK_SH);
                enc = new_enc(cb);
                moe.encode_routed(enc, L.moe, xs[c], Mc[c]);
                end_enc();
                [cb encodeWaitForEvent:(id<MTLSharedEvent>)A.ane_event(c) value:ane_wait[c]];
                enc = new_enc(cb);
                from_plane_h(enc, c, q4m::AneProj::OUT_D, 0, D, moe.shared_slot_buf(), moe.shared_slot_offset(Mc[c]));
                q4m::barrier(enc);
                moe.encode_reduce(enc, ys[c], Mc[c]);
                q4m::barrier(enc);
            } else {
                moe.encode(enc, L.moe, xs[c], ys[c], Mc[c]);
                q4m::barrier(enc);
            }
            if (edit.has_moe(li)) {
                encode_edit(enc, edit.mlp_slot[li], edit.mlp_s[li], ys[c], nil, nil, Mc[c]);
                q4m::barrier(enc);
            }
            const bool need_h_now = st.save_s0 || st.save_sprev || st.apply_loop_cd;
            if (need_h_now) {
                hc.encode_inject(enc, hs[c], ys[c], injs[c], Mc[c]);
                q4m::barrier(enc);
                const uint32_t h_elems = Mc[c] * HC * D;
                if (st.save_s0) {
                    br.encode_copy_f32(enc, hs[c], 0, h_s0s[c], 0, h_elems);
                    q4m::barrier(enc);
                }
                if (st.save_sprev) {
                    br.encode_copy_f32(enc, hs[c], 0, h_sprevs[c], 0, h_elems);
                    q4m::barrier(enc);
                }
                if (st.apply_loop_cd) {
                    const q4m::LoopConfig& lc = loop.config();
                    id ref_buf = (lc.num_passes == 2 || lc.loop_cd_ref == "prev") ? h_sprevs[c] : h_s0s[c];
                    loop.encode_loop_cd(enc, hs[c], ref_buf, hs[c], Mc[c]);
                }
            }
            if (si + 1 < exec_steps.size()) {
                mix(enc, c, si + 1, /*pending=*/!need_h_now);
                to_ane(cb, enc, c, xs[c], D, q4m::AneProj::IN_X, static_cast<int>(exec_steps[si + 1].layer_idx), q4m::AneProj::PACK_IN);
            } else {
                if (!need_h_now) hc.encode_inject(enc, hs[c], ys[c], injs[c], Mc[c]);
                end_enc();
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
        if (df.on && df_total_cap > 0u) {
            const int df_last_slot = df.engine->target_capture_slot(static_cast<int>(layers.size()) - 1);
            if (df_last_slot >= 0) {
                for (int c = 0; c < 2; ++c) {
                    if (df_cap_n[c] == 0u) continue;
                    hc.encode_final(enc, final_hc, hs[c], xs[c], Mc[c]);
                    q4m::barrier(enc);
                    encode_df_capture(enc, xs[c], df_cap_src0[c], df_cap_dst0[c], df_cap_n[c], static_cast<uint32_t>(df_last_slot));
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
        end_enc();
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
    const double wall_ms = (cbs.back().GPUEndTime - cbs.front().GPUStartTime) * 1000.0;
    if (gpu_ms != nullptr) *gpu_ms += wall_ms;
    static const bool prof = std::getenv("MOMETAL_QWEN4_ANE_PROFILE") != nullptr;
    if (prof) {
        double active = 0.0, gap_sum = 0.0;
        for (size_t i = 0; i < cbs.size(); ++i) {
            active += (cbs[i].GPUEndTime - cbs[i].GPUStartTime) * 1000.0;
            if (i > 0) gap_sum += std::max(0.0, (cbs[i].GPUStartTime - cbs[i - 1].GPUEndTime) * 1000.0);
        }
        std::fprintf(stderr, "[qwen4 ane profile] %u+%u tok: span %.1f ms | gpu_active %.1f ms | pos_gaps %.1f ms\n",
                     MA, MB, wall_ms, active, gap_sum);
    }
    if (const std::string err = A.take_error(); !err.empty()) throw std::runtime_error("qwen4: ANE prefill failed: " + err);
    // The MTP layer on each chunk's rows, on the GPU only, one command buffer per chunk (each reads embeddings the CPU
    // gathers while recording it).
    for (int c = 0; c < 2 && mtp.on; ++c) {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = new_enc(cb);
        encode_mtp_sync(enc, tk[c], Mc[c], pc[c], c == 1 && last, false, hs[c]);
        end_enc();
        [cb commit];
        [cb waitUntilCompleted];
        MetalContext::check_command_buffer(cb, "qwen4 MTP prefill");
        if (gpu_ms != nullptr) *gpu_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    }
    if (df.on && df_total_cap > 0u) {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = new_enc(cb);
        encode_df_context_commit(enc, 0u, df_total_cap, df_first_pos);
        end_enc();
        [cb commit];
        [cb waitUntilCompleted];
        MetalContext::check_command_buffer(cb, "qwen4 DFlash prefill commit");
        if (gpu_ms != nullptr) *gpu_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        df.kv_len = static_cast<int>(df_first_pos + df_total_cap);
    }
    mtp_after(last, false);
    if (dumping) dump_files(tokens, MA + MB);
}

// Three chunks (M0, M1, M2) interleaved across two phases per layer: Phase A runs branch_core on GPU and hands core_out
// to ANE L<i>_out; Phase B receives L<i>_out, runs mlp_hc + routed MoE on GPU overlapped with ANE L<i>_sh, then runs
// next-layer attn_hc and hands x to ANE L<i+1>_in. The 3-slot schedule keeps branch_core and PLE strictly in causal order
// (0 -> 1 -> 2) while giving every L_in and L_out pack a full (Phase B + Phase A) GPU shadow.
void Qwen4Model::Impl::run_triple(const int* tokens, uint32_t M0, uint32_t M1, uint32_t M2, bool last, double* gpu_ms) {
    q4m::AneProj& A = *ane;
    const uint32_t R = static_cast<uint32_t>(A.rows());
    const uint32_t D = dims.D, HC = dims.HC, V = static_cast<uint32_t>(info.vocab_size);
    const bool dumping = !dump.dir.empty();
    const uint32_t Mc[3] = {M0, M1, M2};
    const uint32_t pc[3] = {static_cast<uint32_t>(pos), static_cast<uint32_t>(pos) + M0, static_cast<uint32_t>(pos) + M0 + M1};
    const int* tk[3] = {tokens, tokens + M0, tokens + M0 + M1};
    const int nsub[3] = {static_cast<int>((M0 + R - 1u) / R), static_cast<int>((M1 + R - 1u) / R), static_cast<int>((M2 + R - 1u) / R)};
    id hs[3] = {h, h1, h2}, xs[3] = {x, x1, x2}, ys[3] = {y, y1, y2}, injs[3] = {inject, inject1, inject2}, es[3] = {e, e1, e2};
    id h_anchors[3] = {h_anchor, h_anchor1, h_anchor2}, h_sprevs[3] = {h_sprev, h_sprev1, h_sprev2}, h_s0s[3] = {h_s0, h_s01, h_s02};
    const uint32_t VD = bd.Hv * bd.Dv, C = bd.C(), QD = bd.Hq * bd.Dh, KVD = bd.Hkv * bd.Dh;
    const uint32_t out_in = VD;
    if (dumping) dump_alloc(M0 + M1 + M2);
    for (int c = 0; c < 3; ++c) embed.gather_f32(tk[c], static_cast<int>(Mc[c]), static_cast<float*>([(id<MTLBuffer>)es[c] contents]));
    mtp.note(tokens, M0 + M1 + M2);
    df.note(tokens, M0 + M1 + M2);

    uint64_t ane_wait[3] = {0, 0, 0};
    std::vector<id<MTLCommandBuffer>> cbs;
    std::vector<int> cb_kind;   // 0=pro/epi, 1=phase_a, 2=phase_b
    const bool has_sh = A.has_sh();
    const uint32_t idx_dim = (bd.qsa_dims.IH + 1u) * bd.qsa_dims.ID;
    const bool has_idx = bd.qsa && A.plane_channels(q4m::AneProj::OUT_ATTN) == 2u * QD + 2u * KVD + idx_dim;
    size_t committed = 0;
    auto commit = [&](id<MTLCommandBuffer> cb, int kind = 0) {
        cbs.push_back(cb);
        cb_kind.push_back(kind);
        [cb commit];
        ++committed;
    };
    id<MTLComputeCommandEncoder> open = nil;
    auto new_enc = [&](id<MTLCommandBuffer> cb) {
        open = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        return open;
    };
    auto end_enc = [&]() {
        [open endEncoding];
        open = nil;
    };
    OnUnwind unwind([&]() {
        if (open != nil) end_enc();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
        for (size_t i = 0; i < committed; ++i) {
            while (cbs[i].status != MTLCommandBufferStatusCompleted && cbs[i].status != MTLCommandBufferStatusError &&
                   std::chrono::steady_clock::now() < deadline)
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            if (cbs[i].status != MTLCommandBufferStatusCompleted && cbs[i].status != MTLCommandBufferStatusError) A.release_waits();
            [cbs[i] waitUntilCompleted];
        }
        A.abandon();
    });
    const int throw_at = test_throw_layer();
    auto to_ane = [&](id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> enc, int c, id src, uint32_t ch,
                      q4m::AneProj::Plane plane, int L, q4m::AneProj::PackKind kind) {
        for (int b = 0; b < nsub[c]; ++b) {
            const uint32_t m0 = uint32_t(b) * R, rows = std::min(R, Mc[c] - m0);
            br.encode_transpose(enc, false, src, size_t(m0) * ch * 2u, ch, A.buffer(plane, c, b), 0,
                                A.stride(plane), rows, ch);
        }
        end_enc();
        const uint64_t g = A.next_gpu_value(c), a = A.next_ane_value(c);
        [cb encodeSignalEvent:(id<MTLSharedEvent>)A.gpu_event(c) value:g];
        A.submit(L, c, nsub[c], g, a, kind);
        ane_wait[c] = a;
    };
    auto from_plane = [&](id<MTLComputeCommandEncoder> enc, int c, q4m::AneProj::Plane p, uint32_t ch0, uint32_t n, id dst) {
        for (int b = 0; b < nsub[c]; ++b) {
            const uint32_t m0 = uint32_t(b) * R, rows = std::min(R, Mc[c] - m0);
            br.encode_transpose(enc, true, A.buffer(p, c, b), size_t(ch0) * A.stride(p) * 2u, A.stride(p), dst, size_t(m0) * n * 4u, n, n,
                                rows);
        }
    };
    auto from_plane_h = [&](id<MTLComputeCommandEncoder> enc, int c, q4m::AneProj::Plane p, uint32_t ch0, uint32_t n, id dst,
                            size_t dst_off) {
        for (int b = 0; b < nsub[c]; ++b) {
            const uint32_t m0 = uint32_t(b) * R, rows = std::min(R, Mc[c] - m0);
            br.encode_transpose(enc, false, A.buffer(p, c, b), size_t(ch0) * A.stride(p) * 2u, A.stride(p), dst,
                                dst_off + size_t(m0) * n * 2u, n, n, rows);
        }
    };
    uint32_t df_cap_src0[3] = {0u, 0u, 0u}, df_cap_dst0[3] = {0u, 0u, 0u}, df_cap_n[3] = {0u, 0u, 0u};
    uint32_t df_total_cap = 0u, df_first_pos = 0u;
    if (df.on) {
        for (int c = 0; c < 3; ++c) {
            const int c0 = static_cast<int>(pc[c]), c1 = c0 + static_cast<int>(Mc[c]);
            const int keep0 = std::max(c0, df.prefill_keep_from);
            if (keep0 < c1) {
                if (df_total_cap == 0u) df_first_pos = static_cast<uint32_t>(keep0);
                df_cap_src0[c] = static_cast<uint32_t>(keep0 - c0);
                df_cap_dst0[c] = df_total_cap;
                df_cap_n[c] = static_cast<uint32_t>(c1 - keep0);
                df_total_cap += df_cap_n[c];
            }
        }
    }
    auto mix = [&](id<MTLComputeCommandEncoder> enc, int c, size_t si, bool pending) {
        const ExecStep& st = exec_steps[si];
        const size_t li = st.layer_idx;
        const Layer& L = layers[li];
        if (st.save_anchor || st.workspace_entry || st.cross_mixer) {
            if (pending) {
                hc.encode_inject(enc, hs[c], ys[c], injs[c], Mc[c]);
                q4m::barrier(enc);
                pending = false;
            }
            const uint32_t h_elems = Mc[c] * HC * D;
            if (st.save_anchor) {
                br.encode_copy_f32(enc, hs[c], 0, h_anchors[c], 0, h_elems);
                q4m::barrier(enc);
            }
            if (st.workspace_entry)
                loop.encode_workspace_entry(enc, st.pass, h_anchors[c], h_sprevs[c], hs[c], Mc[c],
                                            /*precompute_mixers=*/true, static_cast<uint32_t>(c));
            if (st.cross_mixer)
                loop.encode_mixer(enc, st.pass, static_cast<int>(li), hs[c], h_sprevs[c], Mc[c],
                                  /*z_precomputed=*/true, static_cast<uint32_t>(c));
        }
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
        if (df.on && df_cap_n[c] > 0u && li > 0u) {
            const bool cap_prev = (loop.active() && static_cast<int>(li) == loop.config().core_start)
                                      ? (st.pass == 0)
                                      : st.is_final_pass;
            if (cap_prev) {
                const int df_slot = df.engine->target_capture_slot(static_cast<int>(li) - 1);
                if (df_slot >= 0) encode_df_capture(enc, xs[c], df_cap_src0[c], df_cap_dst0[c], df_cap_n[c], static_cast<uint32_t>(df_slot));
            }
        }
    };
    auto encode_branch_core = [&](id<MTLComputeCommandEncoder> enc, int c, const ExecStep& st) {
        const Layer& L = layers[st.layer_idx];
        if (L.attn) {
            from_plane(enc, c, q4m::AneProj::OUT_ATTN, 0, 2u * QD, br.proj_buf(true, 0));
            from_plane(enc, c, q4m::AneProj::OUT_ATTN, 2u * QD, KVD, br.proj_buf(true, 1));
            from_plane(enc, c, q4m::AneProj::OUT_ATTN, 2u * QD + KVD, KVD, br.proj_buf(true, 2));
            const bool idx_ready = has_idx && L.at.idx.proj.out != 0;
            if (idx_ready) {
                const bool sp = br.qsa().sparse(pc[c], Mc[c]);
                if (sp) from_plane(enc, c, q4m::AneProj::OUT_ATTN, 2u * QD + 2u * KVD, idx_dim, br.qsa().proj());
                else    from_plane(enc, c, q4m::AneProj::OUT_ATTN, 2u * QD + 2u * KVD + bd.qsa_dims.IH * bd.qsa_dims.ID,
                                   bd.qsa_dims.ID, br.qsa().proj());
            }
            q4m::barrier(enc);
            const q4m::KvCache& kc = kv[static_cast<size_t>(st.state)];
            if (!ctx.supports_residency_set()) use_kv_slab_resources(enc, kc, kv_pool.num_slabs(), true);
            br.encode_attn_core(enc, L.at, kc, xs[c], Mc[c], pc[c], false, idx_ready, buf_kv_pt);
        } else {
            from_plane(enc, c, q4m::AneProj::OUT_GDN, 0, C, br.proj_buf(false, 0));
            from_plane(enc, c, q4m::AneProj::OUT_GDN, C, VD, br.proj_buf(false, 1));
            q4m::barrier(enc);
            br.encode_gdn_core(enc, L.gdn, gdn[static_cast<size_t>(st.state)], xs[c], Mc[c], /*z_ready=*/true);
        }
    };
    auto phase_a = [&](size_t si, int c) {
        const ExecStep& st = exec_steps[si];
        const size_t li = st.layer_idx;
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
        [cb encodeWaitForEvent:(id<MTLSharedEvent>)A.ane_event(c) value:ane_wait[c]];
        id<MTLComputeCommandEncoder> enc = new_enc(cb);
        if (c == 1 && static_cast<int>(li) == throw_at)
            throw std::runtime_error("qwen4: test failure at layer " + std::to_string(li));
        encode_branch_core(enc, c, st);
        q4m::barrier(enc);
        to_ane(cb, enc, c, br.core_out(), out_in, q4m::AneProj::IN_OUT, static_cast<int>(li), q4m::AneProj::PACK_OUT);
        commit(cb, 1);
    };
    auto phase_b = [&](size_t si, int c) {
        const ExecStep& st = exec_steps[si];
        const size_t li = st.layer_idx;
        const Layer& L = layers[li];
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
        [cb encodeWaitForEvent:(id<MTLSharedEvent>)A.ane_event(c) value:ane_wait[c]];
        id<MTLComputeCommandEncoder> enc = new_enc(cb);
        from_plane(enc, c, q4m::AneProj::OUT_D, 0, D, ys[c]);
        q4m::barrier(enc);
        if (edit.has_branch(li)) {
            encode_edit(enc, edit.br_slot[li], edit.br_s[li], ys[c], nil, nil, Mc[c]);
            q4m::barrier(enc);
        }
        hc.encode_inject_mix(enc, L.mlp_hc, hs[c], ys[c], xs[c], injs[c], Mc[c]);
        q4m::barrier(enc);
        if (has_sh && Mc[c] >= q4m::Moe::kRoutedMinRows) {
            to_ane(cb, enc, c, xs[c], D, q4m::AneProj::IN_X, static_cast<int>(li), q4m::AneProj::PACK_SH);
            enc = new_enc(cb);
            moe.encode_routed(enc, L.moe, xs[c], Mc[c]);
            end_enc();
            commit(cb, 2);
            cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
            [cb encodeWaitForEvent:(id<MTLSharedEvent>)A.ane_event(c) value:ane_wait[c]];
            enc = new_enc(cb);
            from_plane_h(enc, c, q4m::AneProj::OUT_D, 0, D, moe.shared_slot_buf(), moe.shared_slot_offset(Mc[c]));
            q4m::barrier(enc);
            moe.encode_reduce(enc, ys[c], Mc[c]);
            q4m::barrier(enc);
        } else {
            moe.encode(enc, L.moe, xs[c], ys[c], Mc[c]);
            q4m::barrier(enc);
        }
        if (edit.has_moe(li)) {
            encode_edit(enc, edit.mlp_slot[li], edit.mlp_s[li], ys[c], nil, nil, Mc[c]);
            q4m::barrier(enc);
        }
        const bool need_h_now = st.save_s0 || st.save_sprev || st.apply_loop_cd;
        if (need_h_now) {
            hc.encode_inject(enc, hs[c], ys[c], injs[c], Mc[c]);
            q4m::barrier(enc);
            const uint32_t h_elems = Mc[c] * HC * D;
            if (st.save_s0) {
                br.encode_copy_f32(enc, hs[c], 0, h_s0s[c], 0, h_elems);
                q4m::barrier(enc);
            }
            if (st.save_sprev) {
                br.encode_copy_f32(enc, hs[c], 0, h_sprevs[c], 0, h_elems);
                q4m::barrier(enc);
            }
            if (st.apply_loop_cd) {
                const q4m::LoopConfig& lc = loop.config();
                id ref_buf = (lc.num_passes == 2 || lc.loop_cd_ref == "prev") ? h_sprevs[c] : h_s0s[c];
                loop.encode_loop_cd(enc, hs[c], ref_buf, hs[c], Mc[c]);
            }
        }
        if (si + 1 < exec_steps.size()) {
            mix(enc, c, si + 1, /*pending=*/!need_h_now);
            to_ane(cb, enc, c, xs[c], D, q4m::AneProj::IN_X, static_cast<int>(exec_steps[si + 1].layer_idx), q4m::AneProj::PACK_IN);
        } else {
            if (!need_h_now) hc.encode_inject(enc, hs[c], ys[c], injs[c], Mc[c]);
            end_enc();
        }
        commit(cb, 2);
    };

    for (int c = 0; c < 3; ++c) {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = new_enc(cb);
        if (c == 0 && mtp.commit) {
            encode_commit(enc);
            q4m::barrier(enc);
        }
        hc.encode_tile(enc, es[c], hs[c], Mc[c]);
        q4m::barrier(enc);
        mix(enc, c, 0, false);
        to_ane(cb, enc, c, xs[c], D, q4m::AneProj::IN_X, static_cast<int>(exec_steps[0].layer_idx), q4m::AneProj::PACK_IN);
        commit(cb);
    }
    if (!exec_steps.empty()) {
        phase_a(0, 0);
        phase_a(0, 1);
        phase_b(0, 0);
        phase_a(0, 2);
        phase_b(0, 1);
        for (size_t si = 1; si < exec_steps.size(); ++si) {
            phase_a(si, 0);
            phase_b(si - 1, 2);
            phase_a(si, 1);
            phase_b(si, 0);
            phase_a(si, 2);
            phase_b(si, 1);
        }
        phase_b(exec_steps.size() - 1, 2);
    }
    {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = new_enc(cb);
        const size_t row_bytes = size_t(HC) * D * 4u;
        if (dumping) {
            const uint32_t r0 = dump.first_kept(M0 + M1 + M2);
            const uint32_t base_o[3] = {0u, M0, M0 + M1};
            for (int c = 0; c < 3; ++c) {
                for (uint32_t r = 0; r < Mc[c]; ++r) {
                    const size_t o = size_t(base_o[c]) + r, lrow = o >= r0 ? o - r0 : dump.logit_rows - 1u;
                    br.encode_copy_f32(enc, hs[c], size_t(r) * row_bytes, h_last, 0, HC * D);
                    q4m::barrier(enc);
                    hc.encode_final(enc, final_hc, h_last, x, 1u);
                    q4m::barrier(enc);
                    br.encode_head_argmax(enc, lm_head, x, 0, dump.logits, dump.argmax, lrow * V * 4u, o * 4u);
                    q4m::barrier(enc);
                }
            }
        }
        if (df.on && df_total_cap > 0u) {
            const int df_last_slot = df.engine->target_capture_slot(static_cast<int>(layers.size()) - 1);
            if (df_last_slot >= 0) {
                for (int c = 0; c < 3; ++c) {
                    if (df_cap_n[c] == 0u) continue;
                    hc.encode_final(enc, final_hc, hs[c], xs[c], Mc[c]);
                    q4m::barrier(enc);
                    encode_df_capture(enc, xs[c], df_cap_src0[c], df_cap_dst0[c], df_cap_n[c], static_cast<uint32_t>(df_last_slot));
                    q4m::barrier(enc);
                }
            }
        }
        if (last) {
            br.encode_copy_f32(enc, h2, size_t(M2 - 1u) * row_bytes, h_last, 0, HC * D);
            q4m::barrier(enc);
            hc.encode_final(enc, final_hc, h_last, x, 1u);
            q4m::barrier(enc);
            br.encode_head_argmax(enc, lm_head, x, 0, logits, argmax);
        }
        end_enc();
        commit(cb);
    }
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
    const double wall_ms = (cbs.back().GPUEndTime - cbs.front().GPUStartTime) * 1000.0;
    if (gpu_ms != nullptr) *gpu_ms += wall_ms;
    static const char* prof_env = std::getenv("MOMETAL_QWEN4_ANE_PROFILE");
    if (prof_env != nullptr) {
        const bool verbose = std::string(prof_env) == "2";
        const double t0_gpu = cbs.front().GPUStartTime;
        double active = 0.0, gap_sum = 0.0, a_ms = 0.0, b_ms = 0.0, a_gap = 0.0, b_gap = 0.0;
        for (size_t i = 0; i < cbs.size(); ++i) {
            const double dur = (cbs[i].GPUEndTime - cbs[i].GPUStartTime) * 1000.0;
            active += dur;
            if (cb_kind[i] == 1) a_ms += dur;
            else if (cb_kind[i] == 2) b_ms += dur;
            const double g = (i > 0) ? (cbs[i].GPUStartTime - cbs[i - 1].GPUEndTime) * 1000.0 : 0.0;
            if (g > 0.0) {
                gap_sum += g;
                if (cb_kind[i] == 1) a_gap += g;
                else if (cb_kind[i] == 2) b_gap += g;
            }
            if (verbose && i < 30) {
                std::fprintf(stderr, "  cb[%2zu] kind=%d start=%6.1f end=%6.1f dur=%5.2f gap=%+6.2f\n",
                             i, cb_kind[i], (cbs[i].GPUStartTime - t0_gpu) * 1000.0,
                             (cbs[i].GPUEndTime - t0_gpu) * 1000.0, dur, g);
            }
        }
        std::fprintf(stderr,
                     "[qwen4 ane profile] %u+%u+%u tok: span %.1f ms | gpu_active %.1f (A %.1f B %.1f) | gaps %.1f (A %.1f B %.1f)\n",
                     M0, M1, M2, wall_ms, active, a_ms, b_ms, gap_sum, a_gap, b_gap);
    }
    if (const std::string err = A.take_error(); !err.empty()) throw std::runtime_error("qwen4: ANE prefill failed: " + err);
    for (int c = 0; c < 3 && mtp.on; ++c) {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = new_enc(cb);
        encode_mtp_sync(enc, tk[c], Mc[c], pc[c], c == 2 && last, false, hs[c]);
        end_enc();
        [cb commit];
        [cb waitUntilCompleted];
        MetalContext::check_command_buffer(cb, "qwen4 MTP prefill");
        if (gpu_ms != nullptr) *gpu_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    }
    if (df.on && df_total_cap > 0u) {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = new_enc(cb);
        encode_df_context_commit(enc, 0u, df_total_cap, df_first_pos);
        end_enc();
        [cb commit];
        [cb waitUntilCompleted];
        MetalContext::check_command_buffer(cb, "qwen4 DFlash prefill commit");
        if (gpu_ms != nullptr) *gpu_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        df.kv_len = static_cast<int>(df_first_pos + df_total_cap);
    }
    mtp_after(last, false);
    if (dumping) dump_files(tokens, M0 + M1 + M2);
}

// ------------------------------------------------------------------------------------------------ runtime rank-r output edit
void Qwen4Model::Impl::load_edit(id<MTLDevice> dev, const q4m::EditOptions& opt, int n_layers) {
    namespace fs = std::filesystem;
    if (opt.path.empty() || opt.path == "off" || opt.path == "none") return;
    std::string path = opt.path;
    std::error_code ec;
    if (fs::is_directory(path, ec)) path = (fs::path(path) / "edit.safetensors").string();
    if (!fs::is_regular_file(path, ec)) throw std::runtime_error("qwen4: runtime edit file not found: " + path);
    if ((dims.D & 3u) != 0u || dims.HC > 8u)
        throw std::runtime_error("qwen4: runtime edit requires hidden_size % 4 == 0 and hc_count <= 8");

    const uint64_t fsize = fs::file_size(path, ec);
    if (ec || fsize < 16u) throw std::runtime_error("qwen4: invalid runtime edit file: " + path);
    std::vector<uint8_t> raw(static_cast<size_t>(fsize));
    {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (f == nullptr) throw std::runtime_error("qwen4: cannot open runtime edit file: " + path);
        const size_t nread = std::fread(raw.data(), 1, raw.size(), f);
        std::fclose(f);
        if (nread != raw.size()) throw std::runtime_error("qwen4: short read on runtime edit file: " + path);
    }
    uint64_t hlen = 0;
    std::memcpy(&hlen, raw.data(), 8);
    if (hlen > fsize - 8u || hlen > (64ull << 20)) throw std::runtime_error("qwen4: corrupt safetensors header in " + path);
    const size_t data_base = 8u + static_cast<size_t>(hlen);
    const Json hdr = parse_json(std::string_view(reinterpret_cast<const char*>(raw.data() + 8), static_cast<size_t>(hlen)));
    if (!hdr.is_object()) throw std::runtime_error("qwen4: corrupt safetensors JSON in " + path);

    auto read_f32 = [&](const Json& info, const std::string& key, std::vector<int64_t>& shape) -> std::vector<float> {
        const std::string dt = info["dtype"].as_string();
        const auto& sh = info["shape"].as_array();
        const auto& offs = info["data_offsets"].as_array();
        if (offs.size() != 2) throw std::runtime_error("qwen4 edit: bad data_offsets for " + key);
        const int64_t o0 = offs[0].as_int(-1), o1 = offs[1].as_int(-1);
        if (o0 < 0 || o1 < o0) throw std::runtime_error("qwen4 edit: negative or inverted data_offsets for " + key);
        const size_t s0 = static_cast<size_t>(o0), s1 = static_cast<size_t>(o1);
        if (s1 > raw.size() - data_base) throw std::runtime_error("qwen4 edit: data_offsets out of range for " + key);
        shape.clear();
        size_t numel = 1;
        for (const Json& d : sh) {
            const int64_t v = d.as_int(-1);
            if (v < 0) throw std::runtime_error("qwen4 edit: negative shape dim in " + key);
            shape.push_back(v);
            const size_t sv = static_cast<size_t>(v);
            if (sv != 0u && numel > (std::numeric_limits<size_t>::max() / 4u) / sv)
                throw std::runtime_error("qwen4 edit: tensor shape overflow in " + key);
            numel *= sv;
        }
        const uint8_t* p = raw.data() + data_base + s0;
        std::vector<float> out(numel);
        if (dt == "F32") {
            if (s1 - s0 != numel * 4u) throw std::runtime_error("qwen4 edit: size mismatch for " + key);
            std::memcpy(out.data(), p, numel * 4u);
        } else if (dt == "BF16") {
            if (s1 - s0 != numel * 2u) throw std::runtime_error("qwen4 edit: size mismatch for " + key);
            for (size_t i = 0; i < numel; ++i) {
                uint16_t b = 0;
                std::memcpy(&b, p + i * 2u, 2);
                const uint32_t u = static_cast<uint32_t>(b) << 16;
                std::memcpy(&out[i], &u, 4);
            }
        } else if (dt == "F16") {
            if (s1 - s0 != numel * 2u) throw std::runtime_error("qwen4 edit: size mismatch for " + key);
            for (size_t i = 0; i < numel; ++i) {
                __fp16 h = 0;
                std::memcpy(&h, p + i * 2u, 2);
                out[i] = static_cast<float>(h);
            }
        } else {
            throw std::runtime_error("qwen4 edit: unsupported dtype " + dt + " for " + key);
        }
        return out;
    };

    struct ParsedEntry {
        int layer = -1;
        bool is_branch = false;
        uint32_t rank = 0;
        float scale = 0.0f;
        std::vector<float> bt;   // [rank, D]
    };
    std::vector<ParsedEntry> entries;
    uint32_t max_r = 0u;
    const uint32_t D = dims.D;
    const auto& obj = hdr.as_object();
    for (const auto& [k, info] : obj) {
        if (k == "__metadata__" || k.size() < 3u || k.compare(k.size() - 2u, 2u, ".B") != 0) continue;
        const std::string base = k.substr(0, k.size() - 2u);
        auto sit = obj.find(base + ".s");
        if (sit == obj.end()) throw std::runtime_error("qwen4 edit: missing scale tensor " + base + ".s");

        std::string s = base;
        for (const char* pfx : {"model.language_model.", "language_model.model.", "model."}) {
            const size_t pl = std::strlen(pfx);
            if (s.compare(0, pl, pfx) == 0) { s.erase(0, pl); break; }
        }
        if (s.compare(0, 7, "layers.") != 0) throw std::runtime_error("qwen4 edit: unsupported tensor key " + base);
        if (std::isinf(opt.scale)) throw std::invalid_argument("qwen4 edit: scale override must be finite or NaN");
        const size_t dot = s.find('.', 7);
        if (dot == std::string::npos || dot == 7) throw std::runtime_error("qwen4 edit: malformed layer key " + base);
        const std::string li_str = s.substr(7, dot - 7);
        char* li_end = nullptr;
        const long li_val = std::strtol(li_str.c_str(), &li_end, 10);
        if (li_end != li_str.c_str() + li_str.size() || li_val < 0 || li_val >= n_layers)
            throw std::runtime_error("qwen4 edit: layer index out of range in " + base);
        const int li = static_cast<int>(li_val);
        std::string sub = s.substr(dot + 1);
        if (sub.size() > 7u && sub.compare(sub.size() - 7u, 7u, ".weight") == 0) sub.erase(sub.size() - 7u);

        bool is_branch = false;
        if (sub == "linear_attn.out_proj" || sub == "self_attn.o_proj") {
            is_branch = true;
        } else if (sub == "mlp.experts.down_proj" || sub == "mlp.switch_mlp.down_proj" || sub == "mlp.shared_expert.down_proj") {
            is_branch = false;
        } else {
            throw std::runtime_error("qwen4 edit: unsupported output projection target " + sub + " in " + base);
        }

        std::vector<int64_t> bsh, ssh;
        const std::vector<float> bv = read_f32(info, k, bsh);
        const std::vector<float> sv = read_f32(sit->second, base + ".s", ssh);
        if (bsh.size() != 2 || static_cast<uint32_t>(bsh[0]) != D || bsh[1] < 1 || bsh[1] > 32)
            throw std::runtime_error("qwen4 edit: expected B shape [" + std::to_string(D) + ", 1..32] for " + k);
        if (sv.size() != 1u || !std::isfinite(sv[0])) throw std::runtime_error("qwen4 edit: expected scalar finite s for " + base + ".s");
        const uint32_t r = static_cast<uint32_t>(bsh[1]);
        max_r = std::max(max_r, r);
        ParsedEntry pe;
        pe.layer = li;
        pe.is_branch = is_branch;
        pe.rank = r;
        pe.scale = std::isfinite(opt.scale) ? opt.scale : sv[0];
        pe.bt.resize(size_t(r) * D);
        for (uint32_t d = 0; d < D; ++d)
            for (uint32_t j = 0; j < r; ++j)
                pe.bt[size_t(j) * D + d] = bv[size_t(d) * r + j];
        entries.push_back(std::move(pe));
    }
    if (entries.empty()) throw std::runtime_error("qwen4 edit: no *.B / *.s pairs found in " + path);

    edit.br_slot.assign(static_cast<size_t>(n_layers), -1);
    edit.mlp_slot.assign(static_cast<size_t>(n_layers), -1);
    edit.br_s.assign(static_cast<size_t>(n_layers), 0.0f);
    edit.mlp_s.assign(static_cast<size_t>(n_layers), 0.0f);

    std::vector<std::vector<float>> unique_slots;
    auto intern_slot = [&](const ParsedEntry& pe) -> int32_t {
        std::vector<float> padded(size_t(max_r) * D, 0.0f);
        std::memcpy(padded.data(), pe.bt.data(), pe.bt.size() * sizeof(float));
        for (size_t si = 0; si < unique_slots.size(); ++si) {
            float max_d = 0.0f;
            for (size_t i = 0; i < padded.size(); ++i)
                max_d = std::max(max_d, std::fabs(unique_slots[si][i] - padded[i]));
            if (max_d <= 1e-6f) return static_cast<int32_t>(si);
        }
        unique_slots.push_back(std::move(padded));
        return static_cast<int32_t>(unique_slots.size() - 1u);
    };

    for (const ParsedEntry& pe : entries) {
        const int32_t slot = intern_slot(pe);
        const size_t li = static_cast<size_t>(pe.layer);
        int32_t& dst_slot = pe.is_branch ? edit.br_slot[li] : edit.mlp_slot[li];
        float& dst_s = pe.is_branch ? edit.br_s[li] : edit.mlp_s[li];
        if (dst_slot >= 0) {
            if (dst_slot != slot || std::fabs(dst_s - pe.scale) > 1e-5f)
                throw std::runtime_error("qwen4 edit: layer " + std::to_string(pe.layer) +
                                         " routed and shared MLP down_proj edits have different (B, s); runtime output projection requires a shared subspace");
        } else {
            dst_slot = slot;
            dst_s = pe.scale;
        }
    }

    const size_t slot_floats = size_t(max_r) * D;
    const size_t total_bytes = unique_slots.size() * slot_floats * sizeof(float);
    edit.buf_b = [dev newBufferWithLength:std::max<size_t>(total_bytes, 16u) options:MTLResourceStorageModeShared];
    if (edit.buf_b == nil) throw std::runtime_error("qwen4 edit: failed to allocate Metal buffer");
    float* dst = static_cast<float*>([(id<MTLBuffer>)edit.buf_b contents]);
    for (size_t si = 0; si < unique_slots.size(); ++si)
        std::memcpy(dst + si * slot_floats, unique_slots[si].data(), slot_floats * sizeof(float));

    @autoreleasepool {
        id<MTLLibrary> lib = q4m::compile_library(dev, q4m::proj_edit_kernel("q4_proj_edit"), "runtime edit");
        edit.pso = q4m::make_pipeline(dev, lib, "q4_proj_edit", /*imm_mask=*/0x2u);
    }

    edit.on = true;
    edit.rank = max_r;
    edit.n_slots = static_cast<uint32_t>(unique_slots.size());
    edit.n_br_layers = 0;
    edit.n_mlp_layers = 0;
    float mn = std::numeric_limits<float>::infinity(), mx = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < n_layers; ++i) {
        if (edit.br_slot[static_cast<size_t>(i)] >= 0) {
            ++edit.n_br_layers;
            mn = std::min(mn, edit.br_s[static_cast<size_t>(i)]);
            mx = std::max(mx, edit.br_s[static_cast<size_t>(i)]);
        }
        if (edit.mlp_slot[static_cast<size_t>(i)] >= 0) {
            ++edit.n_mlp_layers;
            mn = std::min(mn, edit.mlp_s[static_cast<size_t>(i)]);
            mx = std::max(mx, edit.mlp_s[static_cast<size_t>(i)]);
        }
    }
    edit.min_s = std::isfinite(mn) ? mn : 0.0f;
    edit.max_s = std::isfinite(mx) ? mx : 0.0f;

    uint64_t fp = 14695981039346656037ull;
    auto hash_bytes = [&](const void* ptr, size_t n) {
        const auto* u = static_cast<const uint8_t*>(ptr);
        for (size_t i = 0; i < n; ++i) fp = (fp ^ u[i]) * 1099511628211ull;
    };
    hash_bytes(dst, total_bytes);
    hash_bytes(edit.br_slot.data(), edit.br_slot.size() * sizeof(int32_t));
    hash_bytes(edit.br_s.data(), edit.br_s.size() * sizeof(float));
    hash_bytes(edit.mlp_slot.data(), edit.mlp_slot.size() * sizeof(int32_t));
    hash_bytes(edit.mlp_s.data(), edit.mlp_s.size() * sizeof(float));
    edit.fingerprint = fp;

    std::fprintf(stderr, "[qwen4] Runtime edit loaded from %s: %u branch + %u MLP layers (%u unique rank-%u bases, %.1f KiB, s=%.2f%s)\n",
                 path.c_str(), edit.n_br_layers, edit.n_mlp_layers, edit.n_slots, edit.rank, total_bytes / 1024.0,
                 edit.max_s, (std::fabs(edit.max_s - edit.min_s) > 1e-4f) ? " (varied)" : "");
}

void Qwen4Model::Impl::encode_edit(id<MTLComputeCommandEncoder> enc, int32_t slot, float scale, id y_buf, id h_buf,
                                   id inj_buf, uint32_t M) const {
    if (!edit.on || slot < 0 || scale == 0.0f || M == 0u) return;
    const bool also_h = (h_buf != nil && inj_buf != nil);
    const q4m::ProjEditParams p{
        M, dims.D, edit.rank, dims.HC,
        static_cast<uint32_t>(slot) * edit.rank * dims.D,
        also_h ? 1u : 0u,
        scale, 0u
    };
    [enc setComputePipelineState:(id<MTLComputePipelineState>)edit.pso];
    bind_buffers(enc, {y_buf, edit.buf_b, also_h ? h_buf : y_buf, also_h ? inj_buf : y_buf});
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// ------------------------------------------------------------------------------------------------ DFlash 2 drafter
void Qwen4Model::Impl::load_dflash(const std::string& model_dir, const std::string& dflash_dir) {
    if (dflash_dir.empty() || dflash_dir == "off" || dflash_dir == "none") return;
    const std::string dir = (dflash_dir == "auto") ? Qwen4Model::find_dflash(model_dir) : dflash_dir;
    if (dir.empty()) return;
    try {
        df.engine = std::make_unique<DFlashEngine>(ctx, dir);
        if (!df.engine->ready()) throw std::runtime_error("failed to initialize DFlash 2 engine");
        const DFlashConfig& c = df.engine->config();
        if (static_cast<uint32_t>(c.hidden_size) != dims.D || static_cast<uint32_t>(c.vocab_size) != lm_head.out)
            throw std::runtime_error("DFlash 2 hidden_size/vocab_size mismatch with Qwen4 target model");
        if (c.block_size < 2 || c.block_size > 8)
            throw std::runtime_error("unsupported DFlash 2 block_size " + std::to_string(c.block_size));
        if (c.head_dim != 128 || c.num_heads <= 0 || c.num_kv_heads <= 0 || (c.num_heads % c.num_kv_heads) != 0)
            throw std::runtime_error("unsupported DFlash 2 attention head geometry");
        if (c.conv_kernel_size != 2 || c.conv_group_size <= 0 || (c.hidden_size % c.conv_group_size) != 0)
            throw std::runtime_error("unsupported DFlash 2 conv geometry");
        for (int tid : c.target_layer_ids) {
            if (tid < 0 || tid >= static_cast<int>(layers.size()))
                throw std::runtime_error("DFlash 2 target_layer_id " + std::to_string(tid) + " out of range");
        }
        if (df.engine->fc().out_dim != dims.D ||
            df.engine->fc().in_dim != static_cast<uint32_t>(c.target_layer_ids.size()) * dims.D)
            throw std::runtime_error("DFlash 2 fc.weight shape mismatch");
        df.on = true;
        std::fprintf(stderr, "[qwen4] DFlash 2 loaded from %s: %d layers, block=%d, causal=%d, top_k=%d, taps=[",
                     dir.c_str(), c.num_layers, c.block_size, c.is_causal ? 1 : 0, c.selector_top_k);
        for (size_t i = 0; i < c.target_layer_ids.size(); ++i)
            std::fprintf(stderr, "%s%d", i ? "," : "", c.target_layer_ids[i]);
        std::fprintf(stderr, "]\n");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[qwen4] Warning: DFlash 2 disabled (%s)\n", e.what());
        df.engine.reset();
        df.on = false;
    }
}

void Qwen4Model::Impl::init_dflash_runtime(id<MTLDevice> dev, int n_gdn, int vocab) {
    const DFlashConfig& c = df.engine->config();
    auto buf = [&](size_t bytes, bool shared) {
        id b = [dev newBufferWithLength:std::max<size_t>(bytes, 16)
                                options:(shared ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate)];
        if (b == nil) throw std::runtime_error("qwen4: DFlash buffer allocation failed");
        return b;
    };
    const uint32_t H = static_cast<uint32_t>(c.hidden_size);
    const uint32_t I_df = static_cast<uint32_t>(c.intermediate_size);
    const uint32_t Hq = static_cast<uint32_t>(c.num_heads);
    const uint32_t Hkv = static_cast<uint32_t>(c.num_kv_heads);
    const uint32_t Dh = static_cast<uint32_t>(c.head_dim);
    const uint32_t B = static_cast<uint32_t>(c.block_size);
    const uint32_t P = B - 1u;
    const uint32_t win = static_cast<uint32_t>(c.sliding_window);
    const uint32_t n_tgt = static_cast<uint32_t>(c.target_layer_ids.size());
    const uint32_t g_dyn = 2u * static_cast<uint32_t>(c.conv_kernel_size) * (H / static_cast<uint32_t>(c.conv_group_size));

    df.sel_top_k = std::clamp<uint32_t>(static_cast<uint32_t>(c.selector_top_k), 1u, 32u);
    df.cap_rows = std::max<uint32_t>(dims.max_rows, win);

    kgen::DflashShapes s;
    s.H = H; s.I = I_df; s.Hq = Hq; s.Hkv = Hkv; s.Dh = Dh;
    s.gs = static_cast<uint32_t>(c.conv_group_size); s.window = win;
    s.n_targets = n_tgt; s.R = static_cast<uint32_t>(c.selector_rank);
    s.top_k = df.sel_top_k; s.is_causal = c.is_causal;
    df.fc_sk = kgen::df_fc_sk(s);
    df.down_sk = kgen::df_down_sk(s);

    std::string why;
    kgen::Library gen_df = kgen::dflash_library(s, &why);
    if (gen_df.source.empty()) throw std::runtime_error("qwen4: DFlash kgen unsupported: " + why);
    gen_df.source += "\n\n" + q4m::df_capture_f16_kernel("q4_df_capture_f16") + "\n";

    const kgen::Library gen_dfr = kgen::dflash_rest_library(s, &why);
    if (gen_dfr.source.empty()) throw std::runtime_error("qwen4: DFlash rest kgen unsupported: " + why);

    auto a8 = [](const DFlashQ4Weight& w) {
        return (w.w.offset & 7u) == 0u && (w.s.offset & 1u) == 0u && (w.b.offset & 1u) == 0u;
    };
    auto a16 = [](const DFlashQ4Weight& w) {
        return (w.w.offset & 15u) == 0u && (w.s.offset & 1u) == 0u && (w.b.offset & 1u) == 0u && (w.in_dim & 31u) == 0u;
    };
    bool kp_a8 = true, qkv_a8 = true, kv_a8 = true, o_a8 = true;
    bool dn_a16 = true, kv_a16 = true, sw_a16 = true;
    const bool fc_a16 = a16(df.engine->fc());
    for (int l = 0; l < c.num_layers; ++l) {
        const DFlashLayerWeights& dl = df.engine->layer(l);
        kp_a8  = kp_a8  && a8(dl.attn_kernel_proj) && a8(dl.mlp_kernel_proj);
        kv_a8  = kv_a8  && a8(dl.k_proj) && a8(dl.v_proj);
        qkv_a8 = qkv_a8 && a8(dl.q_proj) && a8(dl.k_proj) && a8(dl.v_proj);
        o_a8   = o_a8   && a8(dl.o_proj);
        dn_a16 = dn_a16 && a16(dl.down_proj);
        kv_a16 = kv_a16 && a16(dl.k_proj) && a16(dl.v_proj);
        sw_a16 = sw_a16 && a16(dl.gate_proj) && a16(dl.up_proj);
    }
    const bool lmh_a8 = (lm_head.w.offset & 7u) == 0u && (lm_head.s.offset & 1u) == 0u && (lm_head.b.offset & 1u) == 0u;

    const uint32_t fc_roles = (1u << kgen::LIN1_ST) | (1u << kgen::LIN1_P) | (1u << kgen::LIN2_ST) | (1u << kgen::LIN3_ST) |
                              (1u << kgen::LIN8_ST) | (1u << kgen::LIN8_P) | (1u << kgen::LIN8_P8) |
                              (1u << kgen::LIN16_ST) | (1u << kgen::LIN24_ST) | (1u << kgen::LINT_ST);
    const uint32_t dn_roles = (1u << kgen::LIN8_ST) | (1u << kgen::LIN8_P) | (1u << kgen::LIN8_P8);
    const uint32_t kv_roles = (1u << kgen::LIN1_ST) | (1u << kgen::LIN2_ST) | (1u << kgen::LIN3_ST) | (1u << kgen::LIN8_ST) |
                              (1u << kgen::LIN16_ST) | (1u << kgen::LIN24_ST) | (1u << kgen::LINT_ST);
    const std::vector<kgen::LinearShape> df_lin_shapes = {
        {H, n_tgt * H, fc_a16, fc_roles},
        {H, I_df, dn_a16, dn_roles},
        {Hkv * Dh, H, kv_a16, kv_roles},
    };
    bool mlp_ok = false;
    const kgen::Library gen_lin = kgen::engine_library({{I_df, H}}, df_lin_shapes, H, 0u, &mlp_ok, &why);

    const auto t0 = std::chrono::steady_clock::now();
    @autoreleasepool {
        id<MTLLibrary> lib_df  = q4m::compile_library(dev, gen_df.source, "DFlash");
        id<MTLLibrary> lib_dfr = q4m::compile_library(dev, gen_dfr.source, "DFlash rest");
        id<MTLLibrary> lib_lin = q4m::compile_library(dev, gen_lin.source, "DFlash linears");
        for (int r = 0; r < kgen::DF_COUNT; ++r) df.pso_df[r] = q4m::make_pipeline(dev, lib_df, kgen::df_name(r, s));
        df.pso_cap_f16 = q4m::make_pipeline(dev, lib_df, "q4_df_capture_f16", 0x0u, /*tg_mult32=*/false);
        for (int r = 0; r < kgen::DFR_COUNT; ++r) df.pso_dfr[r] = q4m::make_pipeline(dev, lib_dfr, kgen::df_rest_name(r, s));
        df.pso_sw8 = q4m::make_pipeline(dev, lib_lin, kgen::swiglu_name(sw_a16 ? kgen::SW8_A16 : kgen::SW8_U, I_df, H), 0x3Fu);
        auto load_lin = [&](__strong id* dst, uint32_t N, uint32_t K, bool al, uint32_t roles) {
            for (int r = 0; r < kgen::LIN_COUNT; ++r)
                if ((roles >> r) & 1u) dst[r] = q4m::make_pipeline(dev, lib_lin, kgen::linear_name(r, N, K, al), 0x7u);
        };
        load_lin(df.pso_fc, H, n_tgt * H, fc_a16, fc_roles);
        load_lin(df.pso_dn, H, I_df, dn_a16, dn_roles);
        load_lin(df.pso_kv, Hkv * Dh, H, kv_a16, kv_roles);
        df.pso_kp_conv  = df.pso_df[kp_a8  ? kgen::DF_KP_CONV_A16  : kgen::DF_KP_CONV_U];
        df.pso_qkv_fused = df.pso_df[qkv_a8 ? kgen::DF_QKV_A16     : kgen::DF_QKV_U];
        df.pso_kv_fused  = df.pso_df[kv_a8  ? kgen::DF_KV_A16      : kgen::DF_KV_U];
        df.pso_oproj     = df.pso_df[o_a8   ? kgen::DF_OPROJ_A16   : kgen::DF_OPROJ_U];
        df.pso_lmh_q4    = df.pso_dfr[lmh_a8 ? kgen::DFR_LMHEAD_A16 : kgen::DFR_LMHEAD_U];
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[qwen4] DFlash 2 kgen: %zu + %zu kernels compiled in %.0f ms\n",
                 gen_df.kernels.size() + 1u, gen_dfr.kernels.size(), ms);

    // Shared verify state (reuses mtp.gv / mtp.vlogits / mtp.vargmax with the GDN verify tape).
    for (int j = 0; j < n_gdn; ++j) mtp.gv.push_back(br.new_gdn_verify());
    mtp.vlogits = buf(size_t(q4m::Branches::kVerifyRows) * vocab * 4u, false);
    mtp.vargmax = buf(size_t(q4m::Branches::kVerifyRows) * 4u, true);
    init_verify_compact(dev);
    df.dyn.init_priors(static_cast<int>(exec_steps.size()), static_cast<int>(layers.size()));

    const size_t ring_sz = size_t(Hkv) * win * Dh * sizeof(uint16_t);
    df.k_cache.resize(static_cast<size_t>(c.num_layers), nil);
    df.v_cache.resize(static_cast<size_t>(c.num_layers), nil);
    for (int l = 0; l < c.num_layers; ++l) {
        df.k_cache[static_cast<size_t>(l)] = buf(ring_sz, false);
        df.v_cache[static_cast<size_t>(l)] = buf(ring_sz, false);
    }
    const size_t max_chunks = std::max<size_t>(256u, q4m::ceil_div(static_cast<uint32_t>(vocab), 2048u));
    const size_t kv_chunk_bytes = size_t(Df::kCtxChunk) * Hkv * Dh * sizeof(float);
    const uint32_t max_sk = std::max({2u, df.fc_sk, df.down_sk});
    df.buf_capture     = buf(size_t(df.cap_rows) * n_tgt * H * sizeof(uint16_t), false);
    df.buf_h           = buf(size_t(B) * H * sizeof(float), true);
    df.buf_x           = buf(size_t(std::max(Df::kCtxChunk, B)) * H * sizeof(uint16_t), false);
    df.buf_x2          = buf(size_t(B) * H * sizeof(uint16_t), false);
    df.buf_dyn         = buf(size_t(B) * g_dyn * sizeof(float), false);
    df.buf_o           = buf(std::max<size_t>(size_t(B) * H * sizeof(float), DFlashEngine::part_sq_bytes(B, H)), false);
    df.buf_q           = buf(std::max<size_t>(size_t(Df::kCtxChunk) * H * sizeof(float), size_t(B) * Hq * Dh * sizeof(float)), false);
    df.buf_k           = buf(std::max<size_t>(size_t(c.num_layers) * kv_chunk_bytes, size_t(B) * Hkv * Dh * sizeof(float)), false);
    df.buf_v           = buf(std::max<size_t>(size_t(c.num_layers) * kv_chunk_bytes, size_t(B) * Hkv * Dh * sizeof(float)), false);
    df.buf_q_h         = buf(size_t(Hq) * 8u * Dh * sizeof(uint16_t), false);
    df.buf_kn          = buf(size_t(Hkv) * B * Dh * sizeof(uint16_t), false);
    df.buf_vn          = buf(size_t(Hkv) * B * Dh * sizeof(uint16_t), false);
    df.buf_attn_out    = buf(size_t(B) * Hq * Dh * sizeof(uint16_t), false);
    df.buf_split_o     = buf(size_t(Df::kMaxSplitSlots) * Dh * sizeof(uint16_t), false);
    df.buf_split_lse   = buf(size_t(Df::kMaxSplitSlots) * sizeof(float), false);
    df.buf_mlp_mid     = buf(size_t(B) * I_df * sizeof(uint16_t), false);
    df.buf_sk_part     = buf(size_t(max_sk) * std::max<size_t>(B, 8u) * H * sizeof(float), false);
    df.buf_topk_part   = buf(size_t(P) * max_chunks * df.sel_top_k * sizeof(LogitCand), false);
    df.buf_topk_out    = buf(size_t(P) * df.sel_top_k * sizeof(LogitCand), true);
    df.buf_sel_h       = buf(size_t(P) * static_cast<size_t>(c.selector_rank) * sizeof(uint16_t), true);
    df.buf_draft_ids   = buf(size_t(B) * sizeof(int), true);
    df.buf_draft_dists = buf(size_t(P) * sizeof(DraftDist), true);
    df.buf_dummy       = buf(std::max<size_t>(256u, sizeof(DraftDist)), false);
    df.buf_seen_mask   = buf(static_cast<size_t>(vocab), true);
    std::memset([(id<MTLBuffer>)df.buf_seen_mask contents], 0, static_cast<size_t>(vocab));

    // Adaptive draft vocabulary: exact Q4 MMA over small_vocab (98,304 + special tokens) for 100% top-16 recall,
    // switching to 1-bit BitScreen for full-vocab (248k) multilingual contexts (-0.4 ms/round). Target verify always uses full vocab.
    const char* df_head_env = std::getenv("MOMETAL_QWEN4_DF_HEAD");
    if (df_head_env != nullptr && std::string(df_head_env) == "q4") df.bs_mode = 0;
    else if (df_head_env != nullptr && std::string(df_head_env) == "bs") df.bs_mode = 2;
    else df.bs_mode = 1;
    df.bs = (df.bs_mode != 0) && vocab >= 4096 && H % 64u == 0u && H <= 8192u && P >= 1u && P <= 8u;
    df.normal_vocab = std::min<uint32_t>(static_cast<uint32_t>(vocab), 248000u);
    df.small_vocab = std::min<uint32_t>(98304u, df.normal_vocab);
    df.bs_vocab = static_cast<uint32_t>(vocab) / 2048u * 2048u;
    df.bs_small = (df.bs_mode == 2) ? std::min<uint32_t>(98304u, df.bs_vocab) : 0u;
    if (const char* ev = std::getenv("MOMETAL_QWEN4_DF_VOCAB")) {
        const uint32_t req = static_cast<uint32_t>(std::strtoul(ev, nullptr, 10));
        df.small_vocab = (req == 0u || req >= static_cast<uint32_t>(vocab)) ? 0u : (req & ~31u);
        if (df.bs_mode == 2)
            df.bs_small = (req == 0u || req >= df.bs_vocab) ? 0u : std::max<uint32_t>(req / 2048u * 2048u, 4096u);
    }
    if (df.small_vocab >= static_cast<uint32_t>(vocab)) df.small_vocab = 0u;
    if (df.bs_small >= df.bs_vocab) df.bs_small = 0u;
    if (df.bs_mode != 2 && df.small_vocab != 0u) {
        df.buf_row_map = buf(size_t(df.small_vocab + 256u) * sizeof(uint32_t), true);
    }
    if (df.bs) {
        const uint32_t KW = H / 32u;
        const std::vector<std::string> bs_parts = {
            kgen::prelude(), kgen::gemv_helpers(), kgen::head_helpers(), kgen::dflash_helpers(),
            kgen::bs_build("q4_df_bs_build", H),
            kgen::bs_quant_x("q4_df_bs_quant_x", H),
            kgen::bs_score("q4_df_bs_score", H, P),
            kgen::bs_select("q4_df_bs_select"),
            kgen::bs_rescore("q4_df_bs_rescore", H),
            q4m::df_bs_topk_kernel("q4_df_bs_topk"),
        };
        @autoreleasepool {
            id<MTLLibrary> lib_bs = q4m::compile_library(dev, q4m::join_src(bs_parts), "DFlash BitScreen");
            df.p_bs_quant = q4m::make_pipeline(dev, lib_bs, "q4_df_bs_quant_x");
            df.p_bs_score = q4m::make_pipeline(dev, lib_bs, "q4_df_bs_score");
            df.p_bs_select = q4m::make_pipeline(dev, lib_bs, "q4_df_bs_select");
            df.p_bs_rescore = q4m::make_pipeline(dev, lib_bs, "q4_df_bs_rescore");
            df.p_bs_topk = q4m::make_pipeline(dev, lib_bs, "q4_df_bs_topk");
            df.bs_w = buf(size_t(df.bs_vocab) * KW * 4u, false);
            df.bs_meta = buf(size_t(df.bs_vocab) * 8u, false);
            if (df.bs_small != 0u) {
                df.bs_w_small = buf(size_t(df.bs_small) * KW * 4u, false);
                df.bs_meta_small = buf(size_t(df.bs_small) * 8u, false);
            }
            df.bs_xbp = buf(size_t(P) * 3u * KW * 4u, false);
            df.bs_xpc = buf(size_t(P) * 4u, false);
            df.bs_top2 = buf(size_t(P) * 4096u * 8u, false);
            df.bs_cands = buf(size_t(P) * 256u * 4u, false);
            df.bs_cnt = buf(size_t(P) * 4u, false);
            df.bs_ex = buf(size_t(128u) * 4u, true);
            df.bs_y = buf(size_t(P) * 256u * 4u, false);
            df.bs_parts = buf(size_t(P) * 64u * 8u, false);

            id<MTLComputePipelineState> p_build = (id<MTLComputePipelineState>)q4m::make_pipeline(dev, lib_bs, "q4_df_bs_build");
            id<MTLCommandBuffer> bcb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
            id<MTLComputeCommandEncoder> benc = [bcb computeCommandEncoder];
            [benc setComputePipelineState:p_build];
            for (int t = 0; t < (df.bs_small != 0u ? 2 : 1); ++t) {
                const uint32_t rows = (t == 0) ? df.bs_vocab : df.bs_small;
                bind_buffers(benc, {lm_head.w, lm_head.s, lm_head.b,
                                    (t == 0) ? df.bs_w : df.bs_w_small,
                                    (t == 0) ? df.bs_meta : df.bs_meta_small});
                [benc setBytes:&rows length:sizeof(uint32_t) atIndex:5];
                [benc dispatchThreadgroups:MTLSizeMake(q4m::ceil_div(rows, 4u), 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            }
            [benc endEncoding];
            [bcb commit];
            [bcb waitUntilCompleted];
            MetalContext::check_command_buffer(bcb, "qwen4 DFlash BitScreen build");
        }
    }
}

void Qwen4Model::Impl::init_verify_compact(id<MTLDevice> dev) {
    if (mtp.p_vc_scan != nil) return;
    mtp.vcands = [dev newBufferWithLength:size_t(q4m::Branches::kVerifyRows) * Mtp::kMaxVerifyCands * sizeof(LogitCand)
                                  options:MTLResourceStorageModeShared];
    mtp.vcnt = [dev newBufferWithLength:size_t(q4m::Branches::kVerifyRows) * sizeof(uint32_t)
                                options:MTLResourceStorageModeShared];
    if (mtp.vcands == nil || mtp.vcnt == nil) throw std::runtime_error("qwen4: failed to allocate verify compact buffers");
    @autoreleasepool {
        id<MTLLibrary> lib = q4m::compile_library(dev, q4m::vcompact_kernels(), "verify compact");
        mtp.p_vc_clear = q4m::make_pipeline(dev, lib, "q4_vcompact_clear", 0u);
        mtp.p_vc_scan = q4m::make_pipeline(dev, lib, "q4_vcompact_scan", 0u);
        if ([(id<MTLComputePipelineState>)mtp.p_vc_scan maxTotalThreadsPerThreadgroup] < 256u) mtp.p_vc_scan = nil;
    }
}

void Qwen4Model::Impl::encode_df_capture(id<MTLComputeCommandEncoder> enc, id src_f16, uint32_t src_row_off,
                                         uint32_t dst_row_off, uint32_t n_rows, uint32_t slot_idx) const {
    if (n_rows == 0u) return;
    const DFlashConfig& c = df.engine->config();
    const q4m::DFlashCaptureParams cp{n_rows, dims.D, static_cast<uint32_t>(c.target_layer_ids.size()),
                                      slot_idx, src_row_off, dst_row_off};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso_cap_f16];
    bind_buffers(enc, {src_f16, df.buf_capture});
    [enc setBytes:&cp length:sizeof(cp) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(dims.D >> 2, n_rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void Qwen4Model::Impl::encode_df_linear(id<MTLComputeCommandEncoder> enc, const DFlashQ4Weight& w, const __strong id* pso_set,
                                        id x_buf, size_t x_off, id y_buf, size_t y_off, uint32_t M) const {
    if (M == 0u) return;
    const uint32_t N = w.out_dim, K = w.in_dim;
    auto dispatch = [&](int role, uint32_t m, size_t xo, size_t yo, MTLSize grid, MTLSize tg) {
        const q4m::QmmParams p{m, N, K, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)pso_set[role]];
        bind_buffers(enc, {w.w, w.s, w.b, {x_buf, xo}, {y_buf, yo}});
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    };
    if (M == 1u) {
        dispatch(kgen::LIN1_ST, 1u, x_off, y_off, MTLSizeMake(q4m::ceil_div(N, 8u), 1, 1), MTLSizeMake(32, 4, 1));
        return;
    }
    if (M <= 8u) {
        if ((M == 2u || M == 3u) && (K & 63u) == 0u && (x_off & 15u) == 0u)
            dispatch(M == 2u ? kgen::LIN2_ST : kgen::LIN3_ST, M, x_off, y_off,
                     MTLSizeMake(q4m::ceil_div(N, 16u), 1, 1), MTLSizeMake(128, 1, 1));
        else
            dispatch(kgen::LIN8_ST, M, x_off, y_off, MTLSizeMake(q4m::ceil_div(N, 32u), 1, 1), MTLSizeMake(256, 1, 1));
        return;
    }
    auto block = [&](uint32_t m, size_t xo, size_t yo) {
        if (m <= 8u)
            dispatch(kgen::LIN8_ST, m, xo, yo, MTLSizeMake(q4m::ceil_div(N, 32u), 1, 1), MTLSizeMake(256, 1, 1));
        else if (m <= 16u || (m >= 25u && m <= 32u))
            dispatch(kgen::LIN16_ST, m, xo, yo, MTLSizeMake(q4m::ceil_div(N, 32u), q4m::ceil_div(m, 16u), 1), MTLSizeMake(256, 1, 1));
        else
            dispatch(kgen::LIN24_ST, m, xo, yo, MTLSizeMake(q4m::ceil_div(N, 16u), q4m::ceil_div(m, 24u), 1), MTLSizeMake(256, 1, 1));
    };
    if (M > 64u && (M & 63u) != 0u && (M & 63u) <= 48u) {
        const uint32_t main_m = M & ~63u;
        dispatch(kgen::LINT_ST, main_m, x_off, y_off, MTLSizeMake(q4m::ceil_div(N, 64u), main_m / 64u, 1), MTLSizeMake(128, 1, 1));
        block(M - main_m, x_off + size_t(main_m) * K * 2u, y_off + size_t(main_m) * N * 4u);
        return;
    }
    if (M <= 48u) { block(M, x_off, y_off); return; }
    dispatch(kgen::LINT_ST, M, x_off, y_off, MTLSizeMake(q4m::ceil_div(N, 64u), q4m::ceil_div(M, 64u), 1), MTLSizeMake(128, 1, 1));
}

void Qwen4Model::Impl::encode_df_context_commit(id<MTLComputeCommandEncoder> enc, uint32_t cap_row_off,
                                                uint32_t n_rows, uint32_t pos_start) const {
    if (n_rows == 0u) return;
    const DFlashConfig& c = df.engine->config();
    const uint32_t H = static_cast<uint32_t>(c.hidden_size);
    const uint32_t Hkv = static_cast<uint32_t>(c.num_kv_heads);
    const uint32_t Dh = static_cast<uint32_t>(c.head_dim);
    const uint32_t win = static_cast<uint32_t>(c.sliding_window);
    const uint32_t n_tgt = static_cast<uint32_t>(c.target_layer_ids.size());
    const DFlashQ4Weight& fc_w = df.engine->fc();
    const TensorView& hnorm = df.engine->hidden_norm();

    uint32_t done = 0u;
    while (done < n_rows) {
        const uint32_t sub = std::min(n_rows - done, Df::kCtxChunk);
        const size_t cap_off = size_t(cap_row_off + done) * n_tgt * H * sizeof(uint16_t);
        if (sub <= 8u && fc_w.in_dim >= 6144u) {
            const uint32_t sk = (sub == 1u) ? 2u : df.fc_sk;
            const q4m::QmmSkParams sp{sub, fc_w.out_dim, fc_w.in_dim, 0u, sk};
            if (sub == 1u) {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso_fc[kgen::LIN1_P]];
                bind_buffers(enc, {fc_w.w, fc_w.s, fc_w.b, {df.buf_capture, cap_off}, df.buf_sk_part});
                [enc setBytes:&sp length:sizeof(sp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(q4m::ceil_div(fc_w.out_dim, 8u), 1, sk) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
            } else {
                [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso_fc[sk == 8u ? kgen::LIN8_P8 : kgen::LIN8_P]];
                bind_buffers(enc, {fc_w.w, fc_w.s, fc_w.b, {df.buf_capture, cap_off}, df.buf_sk_part});
                [enc setBytes:&sp length:sizeof(sp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(q4m::ceil_div(fc_w.out_dim, 32u), 1, sk) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            q4m::barrier(enc);
            const q4m::DFlashSkNormParams snp{sub, H, sk, c.rms_eps};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso_df[sk == 2u ? kgen::DF_SK_RMSNORM_2 : kgen::DF_SK_RMSNORM_FC]];
            bind_buffers(enc, {df.buf_sk_part, hnorm, df.buf_x});
            [enc setBytes:&snp length:sizeof(snp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(sub, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            q4m::barrier(enc);
        } else {
            encode_df_linear(enc, fc_w, df.pso_fc, df.buf_capture, cap_off, df.buf_q, 0, sub);
            q4m::barrier(enc);
            const q4m::DFlashNormParams np{sub, H, c.rms_eps};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso_df[kgen::DF_RMSNORM]];
            bind_buffers(enc, {df.buf_q, hnorm, df.buf_x});
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(sub, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            q4m::barrier(enc);
        }

        const q4m::DFlashKvWriteParams kp{sub, Hkv, Dh, pos_start + done, win, c.rope_theta, c.rms_eps, 0};
        const size_t kv_slice = size_t(sub) * Hkv * Dh * sizeof(float);
        if (sub <= 8u) {
            for (int l = 0; l < c.num_layers; ++l) {
                const DFlashLayerWeights& dl = df.engine->layer(l);
                const size_t off = size_t(l) * kv_slice;
                df.engine->encode_qkv_fused(enc, df.pso_kv_fused, nullptr, dl.k_proj, dl.v_proj,
                                            df.buf_x, 0, nil, 0, df.buf_k, off, df.buf_v, off, sub, /*trailing_barrier=*/false);
            }
            q4m::barrier(enc);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso_df[kgen::DF_KV_WRITE]];
            [enc setBytes:&kp length:sizeof(kp) atIndex:5];
            for (int l = 0; l < c.num_layers; ++l) {
                const DFlashLayerWeights& dl = df.engine->layer(l);
                const size_t off = size_t(l) * kv_slice;
                bind_buffers(enc, {{df.buf_k, off}, {df.buf_v, off}, dl.k_norm,
                                   df.k_cache[static_cast<size_t>(l)], df.v_cache[static_cast<size_t>(l)]});
                [enc dispatchThreadgroups:MTLSizeMake(Hkv, sub, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            q4m::barrier(enc);
        } else {
            for (int l = 0; l < c.num_layers; ++l) {
                const DFlashLayerWeights& dl = df.engine->layer(l);
                const size_t off = size_t(l) * kv_slice;
                encode_df_linear(enc, dl.k_proj, df.pso_kv, df.buf_x, 0, df.buf_k, off, sub);
                encode_df_linear(enc, dl.v_proj, df.pso_kv, df.buf_x, 0, df.buf_v, off, sub);
            }
            q4m::barrier(enc);
            [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso_df[kgen::DF_KV_WRITE]];
            [enc setBytes:&kp length:sizeof(kp) atIndex:5];
            for (int l = 0; l < c.num_layers; ++l) {
                const DFlashLayerWeights& dl = df.engine->layer(l);
                const size_t off = size_t(l) * kv_slice;
                bind_buffers(enc, {{df.buf_k, off}, {df.buf_v, off}, dl.k_norm,
                                   df.k_cache[static_cast<size_t>(l)], df.v_cache[static_cast<size_t>(l)]});
                [enc dispatchThreadgroups:MTLSizeMake(Hkv, sub, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            q4m::barrier(enc);
        }
        done += sub;
    }
}

void Qwen4Model::Impl::flush_df_pending_commit() {
    if (!df.on || df.pending_commit <= 0) return;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encode_df_context_commit(enc, 0u, static_cast<uint32_t>(df.pending_commit), static_cast<uint32_t>(df.pending_pos));
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        MetalContext::check_command_buffer(cb, "qwen4 DFlash context flush");
    }
    df.kv_len = df.pending_pos + df.pending_commit;
    df.pending_commit = 0;
}

void Qwen4Model::Impl::sync_df_seen_mask(const Sampler* sampler) {
    if (sampler == nullptr || df.buf_seen_mask == nil) return;
    const int V = info.vocab_size;
    const auto& st = sampler->seen_tokens();
    const uint64_t sid = sampler->instance_id();
    const uint64_t sep = sampler->seen_epoch();
    uint8_t* mask = static_cast<uint8_t*>([(id<MTLBuffer>)df.buf_seen_mask contents]);
    if (df.seen_mask_sampler_id == sid && df.seen_mask_epoch == sep && st.size() >= df.seen_mask_synced_n) {
        for (size_t i = df.seen_mask_synced_n; i < st.size(); ++i) {
            const int tok = st[i];
            if (tok >= 0 && tok < V) {
                mask[tok] = 1u;
                df.seen_mask_set.push_back(tok);
            }
        }
        df.seen_mask_synced_n = st.size();
        return;
    }
    for (int tok : df.seen_mask_set) mask[tok] = 0u;
    df.seen_mask_set.clear();
    df.seen_mask_set.reserve(st.size());
    for (int tok : st) {
        if (tok >= 0 && tok < V) {
            mask[tok] = 1u;
            df.seen_mask_set.push_back(tok);
        }
    }
    df.seen_mask_sampler_id = sid;
    df.seen_mask_epoch = sep;
    df.seen_mask_synced_n = st.size();
}

void Qwen4Model::Impl::encode_df_draft_step(id<MTLComputeCommandEncoder> enc, int start_pos, int anchor_token, Sampler* sampler) {
    const DFlashConfig& c = df.engine->config();
    const uint32_t B = static_cast<uint32_t>(c.block_size);
    const uint32_t P = B - 1u;
    const uint32_t H = static_cast<uint32_t>(c.hidden_size);
    const uint32_t I_df = static_cast<uint32_t>(c.intermediate_size);
    const uint32_t Hq = static_cast<uint32_t>(c.num_heads);
    const uint32_t Hkv = static_cast<uint32_t>(c.num_kv_heads);
    const uint32_t Dh = static_cast<uint32_t>(c.head_dim);
    const uint32_t win = static_cast<uint32_t>(c.sliding_window);
    const float eps = c.rms_eps;

    // 0. Commit deferred captured context rows from the previous round into DFlash's KV ring.
    if (df.pending_commit > 0) {
        encode_df_context_commit(enc, 0u, static_cast<uint32_t>(df.pending_commit), static_cast<uint32_t>(df.pending_pos));
        df.kv_len = df.pending_pos + df.pending_commit;
        df.pending_commit = 0;
    }

    const int valid_ctx = std::max(0, df.kv_len - df.ring_valid_from);
    const uint32_t eff_ctx = static_cast<uint32_t>(std::min(valid_ctx, c.sliding_window));
    const uint32_t gqa = Hq / std::max(1u, Hkv);
    uint32_t num_splits = q4m::choose_splits(
        eff_ctx + B, B, Hq, Hkv, Dh, static_cast<uint32_t>(std::max(1, ctx.estimated_gpu_cores())),
        ctx.estimated_bandwidth_gbs(), Df::kMaxSplitSlots, 16u, 16u);
    num_splits = std::clamp(num_splits, 1u, std::min(Df::kMaxSplitSlots / (B * Hq), std::max(1u, (eff_ctx + B + 31u) / 32u)));

    const q4m::DFlashNormParams np_b{B, H, eps};
    const q4m::DFlashQkvPrepParams qkvp{B, Hq, Hkv, Dh, static_cast<uint32_t>(start_pos), c.rope_theta, eps, 0};
    q4m::UnifiedAttnParams up{};
    up.Q_batch = B;
    up.kv_len = static_cast<uint32_t>(df.kv_len);
    up.q_start_pos = static_cast<uint32_t>(start_pos);
    up.num_splits = num_splits;
    up.scale_log2 = (1.0f / std::sqrt(static_cast<float>(Dh))) * 1.4426950408889634f;
    up.window_size = win;
    up.sink_tokens = static_cast<uint32_t>(std::max(0, df.ring_valid_from));
    up.ring_capacity = win;
    up.mask_mode = 2u;
    up.mask_base_pos = static_cast<uint32_t>(start_pos);
    up.min_q_pos = static_cast<uint32_t>(start_pos);
    up.max_q_pos = static_cast<uint32_t>(start_pos) + B - 1u;
    up.num_q_heads = Hq;
    up.num_kv_heads = Hkv;
    up.head_dim = Dh;
    up.flags = q4m::UATTN_FLAG_OUT_F16 | q4m::UATTN_FLAG_Q_HALF_H8;

    // 1. Layer-0 input layernorm (buf_h already populated on CPU by embed.gather_f32).
    if (c.num_layers > 0) {
        [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso_df[kgen::DF_RMSNORM]];
        bind_buffers(enc, {df.buf_h, df.engine->layer(0).input_layernorm, df.buf_x});
        [enc setBytes:&np_b length:sizeof(np_b) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        q4m::barrier(enc);
    }

    // 2. Five DFlash 2 layers (causal GQA + dynamic causal conv + SwiGLU MLP).
    for (int l = 0; l < c.num_layers; ++l) {
        const DFlashLayerWeights& dl = df.engine->layer(l);
        df.engine->encode_kernel_proj_conv_prep(enc, df.pso_kp_conv, dl.attn_kernel_proj, dl.attn_base_kernel,
                                                df.buf_x, 0, df.buf_dyn, 0, df.buf_x2, 0, B);
        df.engine->encode_qkv_fused(enc, df.pso_qkv_fused, &dl.q_proj, dl.k_proj, dl.v_proj,
                                    df.buf_x2, 0, df.buf_q, 0, df.buf_k, 0, df.buf_v, 0, B);

        [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso_df[kgen::DF_QKV_PREP]];
        bind_buffers(enc, {df.buf_q, df.buf_k, df.buf_v, dl.q_norm, dl.k_norm, df.buf_q_h, df.buf_kn, df.buf_vn});
        [enc setBytes:&qkvp length:sizeof(qkvp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(Hq + Hkv, 8, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        q4m::barrier(enc);

        const uint32_t n_qtiles = q4m::ceil_div(B * gqa, 16u);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso_dfr[kgen::DFR_ATTN_P1]];
        bind_buffers(enc, {df.buf_q_h, df.k_cache[static_cast<size_t>(l)], df.v_cache[static_cast<size_t>(l)],
                           df.buf_dummy, df.buf_dummy, df.buf_dummy,
                           num_splits == 1u ? df.buf_attn_out : df.buf_split_o,
                           num_splits == 1u ? df.buf_dummy : df.buf_split_lse});
        [enc setBytes:&up length:sizeof(up) atIndex:8];
        bind_buffers(enc, {df.buf_dummy, df.buf_dummy, df.buf_dummy, df.buf_kn, df.buf_vn}, 9);
        [enc dispatchThreadgroups:MTLSizeMake(n_qtiles, Hkv, num_splits) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        q4m::barrier(enc);
        if (num_splits > 1u) {
            [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso_dfr[kgen::DFR_ATTN_P2]];
            bind_buffers(enc, {df.buf_split_o, df.buf_split_lse, df.buf_dummy, df.buf_attn_out});
            [enc setBytes:&up length:sizeof(up) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(Hq, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            q4m::barrier(enc);
        }

        df.engine->encode_o_proj_conv_fin_norm(
            enc, df.pso_oproj, df.pso_df[kgen::DF_RMS_APPLY], dl.o_proj, dl.attn_base_kernel,
            dl.post_attention_layernorm, df.buf_attn_out, 0, df.buf_dyn, 0, df.buf_h, 0,
            df.buf_o, 0, df.buf_x, 0, B, 0u);
        df.engine->encode_kernel_proj_conv_prep(enc, df.pso_kp_conv, dl.mlp_kernel_proj, dl.mlp_base_kernel,
                                                df.buf_x, 0, df.buf_dyn, 0, df.buf_x2, 0, B);

        const q4m::QmmParams swp{B, I_df, H, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso_sw8];
        bind_buffers(enc, {dl.gate_proj.w, dl.gate_proj.s, dl.gate_proj.b,
                           dl.up_proj.w, dl.up_proj.s, dl.up_proj.b, df.buf_x2, df.buf_mlp_mid});
        [enc setBytes:&swp length:sizeof(swp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(q4m::ceil_div(I_df, 16u), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        q4m::barrier(enc);

        const bool is_last = (l + 1 == c.num_layers);
        const TensorView& next_norm_w = is_last ? df.engine->norm() : df.engine->layer(l + 1).input_layernorm;
        const uint32_t sk = df.down_sk;
        const q4m::QmmSkParams sp{B, H, I_df, 0u, sk};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso_dn[sk == 8u ? kgen::LIN8_P8 : kgen::LIN8_P]];
        bind_buffers(enc, {dl.down_proj.w, dl.down_proj.s, dl.down_proj.b, df.buf_mlp_mid, df.buf_sk_part});
        [enc setBytes:&sp length:sizeof(sp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(q4m::ceil_div(H, 32u), 1, sk) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        q4m::barrier(enc);
        if (H <= 2048u && sk <= 2u) {
            const q4m::DFlashSkConvNormParams scnp{B, H, static_cast<uint32_t>(c.conv_group_size), 1u, is_last ? 1u : 0u, sk, eps};
            [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso_df[kgen::DF_SK_CONV_FIN_NORM]];
            bind_buffers(enc, {df.buf_sk_part, df.buf_dyn, dl.mlp_base_kernel, df.buf_h, next_norm_w, df.buf_x});
            [enc setBytes:&scnp length:sizeof(scnp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            q4m::barrier(enc);
        } else {
            df.engine->encode_sk_reduce_conv_fin_norm(
                enc, df.pso_df[kgen::DF_SK_CONV_ADD], df.pso_df[kgen::DF_RMS_APPLY], dl.mlp_base_kernel, next_norm_w,
                df.buf_sk_part, 0, df.buf_dyn, 0, df.buf_h, 0, df.buf_o, 0, df.buf_x, 0, B, sk, is_last ? 1u : 0u);
        }
    }

    // 3. Selector hidden projection + BitScreen (or Q4 MMA) lm_head top-K + GPU candidate selector.
    {
        const TensorView& hp = df.engine->selector_hidden_proj();
        const q4m::DFlashHiddenProjParams hpp{P, static_cast<uint32_t>(c.selector_rank), H};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)df.pso_df[kgen::DF_HIDDEN_PROJ]];
        bind_buffers(enc, {df.buf_x, hp, df.buf_sel_h});
        [enc setBytes:&hpp length:sizeof(hpp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(q4m::ceil_div(hpp.R, 4u), q4m::ceil_div(P, 8u), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    const bool small_v = df.use_small();
    const bool run_bs = df.bs && (df.bs_mode == 2 || !small_v);
    if (run_bs) {
        const uint32_t KW = H / 32u;
        [enc setComputePipelineState:(id<MTLComputePipelineState>)df.p_bs_quant];
        bind_buffers(enc, {df.buf_x, df.bs_xbp, df.bs_xpc});
        [enc setBytes:&P length:sizeof(P) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(P, 1, 1) threadsPerThreadgroup:MTLSizeMake((KW + 31u) & ~31u, 1, 1)];
        q4m::barrier(enc);
        struct BitScreenParamsHost { uint32_t V, B, n_extra, R; };
        const bool small_bs = (df.bs_mode == 2) && df.use_bs_small();
        const uint32_t bs_rows = small_bs ? df.bs_small : df.bs_vocab;
        const BitScreenParamsHost bp{bs_rows, P, small_bs ? df.bs_extra_small : df.bs_extra, bs_rows >> 11};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)df.p_bs_score];
        bind_buffers(enc, {small_bs ? df.bs_w_small : df.bs_w, small_bs ? df.bs_meta_small : df.bs_meta,
                           df.bs_xbp, df.bs_xpc, df.bs_top2});
        [enc setBytes:&bp length:sizeof(bp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        q4m::barrier(enc);
        [enc setComputePipelineState:(id<MTLComputePipelineState>)df.p_bs_select];
        bind_buffers(enc, {df.bs_top2, df.bs_ex, df.bs_cands, df.bs_cnt});
        [enc setBytes:&bp length:sizeof(bp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(P, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        q4m::barrier(enc);
        const q4m::QmmParams qp{P, 256u, H, 0u};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)df.p_bs_rescore];
        bind_buffers(enc, {lm_head.w, lm_head.s, lm_head.b, df.buf_x, df.bs_cands, df.bs_cnt, df.bs_y, df.bs_parts});
        [enc setBytes:&qp length:sizeof(qp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(64, P, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        q4m::barrier(enc);
        const q4m::DFlashBsTopkParams tkp{P, df.sel_top_k};
        [enc setComputePipelineState:(id<MTLComputePipelineState>)df.p_bs_topk];
        bind_buffers(enc, {df.bs_y, df.bs_cands, df.bs_cnt, df.buf_topk_out});
        [enc setBytes:&tkp length:sizeof(tkp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, P, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        q4m::barrier(enc);
    } else {
        DFlashGpuLmHeadArgs lha{};
        lha.x_f16_buf       = df.buf_x;
        lha.logits_buf      = mtp.vlogits;
        lha.row_map_buf     = small_v ? df.buf_row_map : nil;
        lha.part_cands_buf  = df.buf_topk_part;
        lha.out_cands_buf   = df.buf_topk_out;
        lha.num_rows        = P;
        lha.v_eff           = small_v ? df.small_rows : static_cast<uint32_t>(info.vocab_size);
        lha.max_part_chunks = std::max<uint32_t>(256u, q4m::ceil_div(static_cast<uint32_t>(info.vocab_size), 2048u));
        lha.top_k           = df.sel_top_k;
        df.engine->encode_lmhead_topk_fast(enc, df.pso_lmh_q4, df.pso_dfr[kgen::DFR_TOPK_P1_IDX],
                                           df.pso_df[kgen::DF_TOPK_P2], lm_head.w, lm_head.s, lm_head.b, lha);
    }
    if (df.engine->has_gpu_codebooks() && df.pso_dfr[kgen::DFR_CAND_SELECT] != nil) {
        DFlashGpuSelectArgs sa{};
        sa.topk_cands_buf      = df.buf_topk_out;
        sa.sel_h_f16_buf       = df.buf_sel_h;
        sa.out_token_ids_buf   = df.buf_draft_ids;
        sa.out_draft_dists_buf = df.buf_draft_dists;
        sa.anchor_token        = anchor_token;
        sa.write_anchor_at_0   = true;
        sa.cand_k              = df.sel_top_k;
        if (sampler != nullptr) {
            const SamplerConfig& sc = sampler->config();
            sa.sampled          = !sampler->is_greedy();
            sa.temperature      = sc.temperature;
            sa.top_k            = sc.top_k;
            sa.top_p            = sc.top_p;
            sa.repeat_penalty   = sc.repeat_penalty;
            sa.presence_penalty = sc.presence_penalty;
            sa.seed             = sampler->next_seed();
            if (sampler->has_penalties() && df.buf_seen_mask != nil) {
                sync_df_seen_mask(sampler);
                sa.seen_mask_buf = df.buf_seen_mask;
                sa.seen_mask_len = static_cast<uint32_t>(info.vocab_size);
            }
        }
        df.engine->encode_candidate_select(enc, df.pso_dfr[kgen::DFR_CAND_SELECT], sa);
    }
}

// ------------------------------------------------------------------------------------------------ multi-token prediction
void Qwen4Model::Impl::load_mtp(const std::string& model_dir, const std::string& mtp_dir, int depth) {
    namespace fs = std::filesystem;
    std::string dir = mtp_dir;
    if (dir.empty() || dir == "off" || dir == "none") return;
    if (dir == "auto") {
        dir = Qwen4Model::find_mtp(model_dir);
        if (dir.empty()) return;
    }
    Mtp& T = mtp;
    if (fs::is_directory(dir)) {
        bool any = false;
        for (const auto& entry : fs::directory_iterator(dir))
            if (entry.path().extension() == ".safetensors") {
                T.store.load_file(ctx.device(), entry.path().string(), /*prefetch_now=*/true, {}, /*allow_unaligned_q4=*/true);
                any = true;
            }
        if (!any) throw std::runtime_error("qwen4: no .safetensors file in the MTP directory " + dir);
    } else {
        T.store.load_file(ctx.device(), dir, /*prefetch_now=*/true, {}, /*allow_unaligned_q4=*/true);
    }
    if (!T.store.has("mtp.fc_embedding.weight"))
        throw std::runtime_error("qwen4: " + dir + " holds no mtp.fc_embedding (a Qwen4 MTP head, 4-bit g64, is expected)");
    const uint32_t D = dims.D, HC = dims.HC;
    T.fc_e = q4m::load_q4w(T.store, "mtp.fc_embedding");
    T.fc_h = q4m::load_q4w(T.store, "mtp.fc_hidden");
    T.w_e = T.store.get("mtp.pre_fc_norm_embedding.weight");
    T.w_h = T.store.get("mtp.pre_fc_norm_hidden.weight");
    if (T.fc_e.out != D || T.fc_e.in != D || T.fc_h.out != D || T.fc_h.in != D || T.w_e.dtype != DType::BF16 ||
        T.w_h.dtype != DType::BF16 || T.w_e.numel() != int64_t(D) || T.w_h.numel() != int64_t(HC) * D)
        throw std::runtime_error("qwen4: MTP fc_embedding / fc_hidden / pre_fc norms do not match hidden_size and hc_count");
    T.attn_hc = q4m::load_hc(T.store, "mtp.layers.0.attn_hyper_connection");
    T.mlp_hc = q4m::load_hc(T.store, "mtp.layers.0.mlp_hyper_connection");
    T.final_hc = q4m::load_hc(T.store, "mtp.hyper_connection_mixer");
    T.at = q4m::load_attn(T.store, "mtp.layers.0.self_attn");
    if (bd.qsa && T.store.has("mtp.layers.0.self_attn.indexer.index_qk_proj.weight"))   // past 2048 tokens: sparse, as the main model
        T.at.idx = q4m::load_qsa(T.store, "mtp.layers.0.self_attn.indexer", bd.qsa_dims);
    T.moe = q4m::load_moe(T.store, "mtp.layers.0.mlp");
    // The token embedding table on the GPU (pages of the model's own shard, no copy) for the rows whose token the GPU
    // chose.
    T.estore.load_dir_only(ctx.device(), model_dir, {"model.embed_tokens.", "language_model.model.embed_tokens."},
                           /*prefetch_now=*/false, /*allow_unaligned_q4=*/true);
    if (T.estore.has("language_model.model.embed_tokens.weight")) T.estore.strip_key_prefix("language_model.");
    T.emb = q4m::load_q4w(T.estore, "model.embed_tokens");
    if (T.emb.in != D) throw std::runtime_error("qwen4: model.embed_tokens is not [vocab, hidden_size] (4-bit g64)");
    T.depth = depth > 0 ? depth : 1;   // one draft per round: as fast as two (tau2 0.7-0.9) on the 4 greedy prompts, simpler
    if (const char* e = std::getenv("MOMETAL_QWEN4_MTP_TAU")) T.tau = std::strtof(e, nullptr);
    if (T.tau <= 0.0f) T.tau2 = 0.0f;
    if (const char* e = std::getenv("MOMETAL_QWEN4_MTP_TAU2")) T.tau2 = std::strtof(e, nullptr);
    T.on = true;
    std::fprintf(stderr, "[qwen4] MTP head loaded from %s: %d draft tokens per round\n", dir.c_str(), T.depth);
}

// The commit of the last verify call: the recurrent layers advanced by the kept rows, the PLE conv state recomputed for
// them.
void Qwen4Model::Impl::encode_commit(id<MTLComputeCommandEncoder> enc) {
    Mtp& T = mtp;
    if (!T.commit) return;
    for (const ExecStep& st : exec_steps) {
        const Layer& L = layers[st.layer_idx];
        if (!L.attn) br.encode_gdn_commit(enc, L.gdn, gdn[static_cast<size_t>(st.state)], T.gv[static_cast<size_t>(st.state)], T.keep, T.vM);
    }
    for (auto& p : ples) p->encode_keep(enc);
    T.commit = false;
}

// The MTP layer on `rows` rows: hidden states hin rows [0, rows), token embeddings e rows [e_row0, e_row0 + rows), RoPE
// positions pos0.. (its KV cache rows); output streams in mtp.h rows [0, rows).
void Qwen4Model::Impl::encode_mtp_layer(id<MTLComputeCommandEncoder> enc, uint32_t rows, uint32_t pos0, size_t e_row0) {
    Mtp& T = mtp;
    const uint32_t D = dims.D, HC = dims.HC;
    struct RowNormRtHost { uint32_t M, D; float eps; };
    const RowNormRtHost pe{rows, D, dims.eps}, ph{rows, HC * D, dims.eps};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)T.rms_e];
    bind_buffers(enc, {{T.e, e_row0 * D * 4u}, T.w_e, T.ne});
    [enc setBytes:&pe length:sizeof(pe) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc setComputePipelineState:(id<MTLComputePipelineState>)T.rms_h];
    bind_buffers(enc, {T.hin, T.w_h, T.nh});
    [enc setBytes:&ph length:sizeof(ph) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    q4m::barrier(enc);
    br.encode_linear(enc, T.fc_e, T.ne, 0, T.fe, 0, rows);
    br.encode_linear(enc, T.fc_h, T.nh, 0, T.fh, 0, rows * HC);
    q4m::barrier(enc);
    [enc setComputePipelineState:(id<MTLComputePipelineState>)T.fuse];
    bind_buffers(enc, {T.fe, T.fh, T.h});
    [enc setBytes:&rows length:sizeof(rows) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(size_t(rows) * HC * D / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    q4m::barrier(enc);
    hc.encode_mix(enc, T.attn_hc, T.h, x, inject, rows);
    q4m::barrier(enc);
    const bool fuse_inj = (rows <= 3u);
    if (!ctx.supports_residency_set()) use_kv_slab_resources(enc, T.kv, mtp_pool.num_slabs(), true);
    br.encode_attn(enc, T.at, T.kv, x, y, rows, pos0, fuse_inj ? T.h : nil, fuse_inj ? inject : nil, buf_mtp_pt);
    q4m::barrier(enc);
    if (fuse_inj) hc.encode_mix(enc, T.mlp_hc, T.h, x, inject, rows);
    else          hc.encode_inject_mix(enc, T.mlp_hc, T.h, y, x, inject, rows);
    q4m::barrier(enc);
    if (rows > q4m::Branches::kDecodeRows || !moe.encode_inject(enc, T.moe, x, y, T.h, inject, rows)) {
        moe.encode(enc, T.moe, x, y, rows);
        q4m::barrier(enc);
        hc.encode_inject(enc, T.h, y, inject, rows);
    }
}

// e rows [e_row0, e_row0 + rows) = the embeddings of the token ids in `ids` (uint, on the GPU).
void Qwen4Model::Impl::encode_embed_gpu(id<MTLComputeCommandEncoder> enc, id ids, uint32_t rows, size_t e_row0) {
    Mtp& T = mtp;
    const uint32_t KW = dims.D / 8u;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)T.p_embed];
    bind_buffers(enc, {T.emb.w, T.emb.s, T.emb.b, ids, {T.e, e_row0 * dims.D * 4u}});
    [enc dispatchThreads:MTLSizeMake(KW, rows, 1) threadsPerThreadgroup:MTLSizeMake(KW, 1, 1)];
}

void Qwen4Model::Impl::encode_draft_head(id<MTLComputeCommandEncoder> enc) {
    Mtp& T = mtp;
    hc.encode_final(enc, T.final_hc, T.hlast, x, 1u);
    q4m::barrier(enc);
    if (!T.bs) {
        br.encode_head_argmax(enc, lm_head, x, 0, T.logits, T.argmax, 0, 0, /*skip_logits=*/true);
        return;
    }
    const uint32_t B = 1u, KW = dims.D / 32u;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)T.p_quant];   // x -> 3 bitplanes and their weighted popcount
    bind_buffers(enc, {x, T.bs_xbp, T.bs_xpc});
    [enc setBytes:&B length:sizeof(B) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake((KW + 31u) & ~31u, 1, 1)];
    q4m::barrier(enc);
    struct BitScreenParamsHost { uint32_t V, B, n_extra, R; };
    const bool small = T.use_small();
    const uint32_t rows = small ? T.bs_small : T.bs_vocab;
    const BitScreenParamsHost bp{rows, B, small ? T.bs_extra_small : T.bs_extra, rows >> 11};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)T.p_score];   // per-simdgroup top 2 of the screen
    bind_buffers(enc, {small ? T.bs_w_small : T.bs_w, small ? T.bs_meta_small : T.bs_meta, T.bs_xbp, T.bs_xpc, T.bs_top2});
    [enc setBytes:&bp length:sizeof(bp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    q4m::barrier(enc);
    [enc setComputePipelineState:(id<MTLComputePipelineState>)T.p_select];  // up to 256 candidates, extras appended
    bind_buffers(enc, {T.bs_top2, T.bs_ex, T.bs_cands, T.bs_cnt});
    [enc setBytes:&bp length:sizeof(bp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    q4m::barrier(enc);
    const q4m::QmmParams qp{B, 256u, dims.D, 0u};
    [enc setComputePipelineState:(id<MTLComputePipelineState>)T.p_rescore]; // Q4 logits of the candidates, 64 maxima
    bind_buffers(enc, {lm_head.w, lm_head.s, lm_head.b, x, T.bs_cands, T.bs_cnt, T.bs_y, T.bs_parts});
    [enc setBytes:&qp length:sizeof(qp) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(64, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
    q4m::barrier(enc);
    const uint32_t n_parts = 64u;
    [enc setComputePipelineState:(id<MTLComputePipelineState>)T.p_argmax];
    bind_buffers(enc, {T.bs_parts, T.argmax});
    [enc setBytes:&n_parts length:sizeof(n_parts) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// Recorded behind a main-model call of M rows (tokens) at pos_before: the MTP layer on the pending row (if its next
// token is not the one it ran with: tokens[0]) and on the call's rows, row j with next token tokens[j + 1]; the last
// row's next token is the call's argmax on the GPU when the call ends in one (last), every row's own argmax for a
// verify. Then the draft head on the row of the last emitted token (a verify: row n, found on the GPU) and its
// main-model streams to hpend. Without an argmax (an inner prefill chunk) the last row stays pending.
void Qwen4Model::Impl::encode_mtp_sync(id<MTLComputeCommandEncoder> enc, const int* tokens, uint32_t M, uint32_t pos_before,
                                       bool last, bool verify, id hm) {
    Mtp& T = mtp;
    const uint32_t D = dims.D, row = dims.HC * dims.D, R = dims.max_rows;
    float* ef = static_cast<float*>([(id<MTLBuffer>)T.e contents]);
    const bool pend_row = !verify && (T.pend == 1 || (T.pend == 2 && tokens[0] != T.guess));
    const bool gpu_last = verify || last;
    const uint32_t np = pend_row ? 1u : 0u, nc = gpu_last ? M : M - 1u;   // pending rows, call rows run now
    // CPU-known next tokens: the pending row's (tokens[0]), then call rows j < M - 1 outside a verify (tokens[j + 1]).
    std::vector<int> known;
    if (pend_row) known.push_back(tokens[0]);
    if (!verify) known.insert(known.end(), tokens + 1, tokens + M);
    // e rows: [pending][call rows]; the pending row alone first when both do not fit in R rows.
    const bool split = np + nc > R;
    if (pend_row) {
        br.encode_copy_f32(enc, T.hpend, 0, T.hin, 0, row);
        if (split) {
            embed.gather_f32(known.data(), 1, ef);
            q4m::barrier(enc);
            encode_mtp_layer(enc, 1u, pos_before - 1u, 0);
            q4m::barrier(enc);
        }
    }
    const uint32_t r0 = split ? 0u : np;          // hin / e row of call row 0
    const size_t e0 = split ? size_t(R) : 0u;     // e row of hin row 0 in the call's pass
    if (nc > 0) br.encode_copy_f32(enc, hm, 0, T.hin, size_t(r0) * row * 4u, nc * row);
    const size_t n_known = split ? known.size() - 1u : known.size();
    if (n_known > 0) embed.gather_f32(known.data() + (split ? 1 : 0), static_cast<int>(n_known), ef + e0 * D);
    if (verify) encode_embed_gpu(enc, T.vargmax, M, e0);
    else if (last) encode_embed_gpu(enc, argmax, 1u, e0 + r0 + M - 1u);
    const uint32_t rows = r0 + nc;
    if (rows > 0) {
        q4m::barrier(enc);
        encode_mtp_layer(enc, rows, pos_before - r0, e0);
    }
    q4m::barrier(enc);
    if (verify) {   // row n: n = the leading drafts equal to the verify's argmax rows
        const uint32_t k = M - 1u;
        [enc setComputePipelineState:(id<MTLComputePipelineState>)T.p_pick];
        bind_buffers(enc, {T.dtok, T.vargmax, T.h, hm, T.hlast, T.hpend, T.nacc});
        [enc setBytes:&k length:sizeof(k) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    } else {
        if (gpu_last) br.encode_copy_f32(enc, T.h, size_t(rows - 1u) * row * 4u, T.hlast, 0, row);
        br.encode_copy_f32(enc, hm, size_t(M - 1u) * row * 4u, T.hpend, 0, row);
    }
    if (gpu_last) {
        q4m::barrier(enc);
        encode_draft_head(enc);
    }
    T.pend = gpu_last ? 2 : 1;
}

// One draft step in its own command buffer: the MTP layer on one row at pos0 with `token`, whose hidden state is hpend
// (the main model's, the pending row) or hlast (the previous draft step's output streams); its streams to hlast, then
// the draft head (mtp.argmax). Returns GPU ms.
double Qwen4Model::Impl::run_mtp_step(uint32_t pos0, int token, bool from_pend, bool wait) {
    Mtp& T = mtp;
    const uint32_t row = dims.HC * dims.D;
    embed.gather_f32(&token, 1, static_cast<float*>([(id<MTLBuffer>)T.e contents]));
    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_unretained_command_buffer();
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
    br.encode_copy_f32(enc, from_pend ? T.hpend : T.hlast, 0, T.hin, 0, row);
    q4m::barrier(enc);
    encode_mtp_layer(enc, 1u, pos0, 0);
    q4m::barrier(enc);
    br.encode_copy_f32(enc, T.h, 0, T.hlast, 0, row);
    q4m::barrier(enc);
    encode_draft_head(enc);
    [enc endEncoding];
    [cb commit];
    if (!wait) {
        T.chain_cb = cb;
        return 0.0;
    }
    while (cb.status < MTLCommandBufferStatusCompleted) {}
    MetalContext::check_command_buffer(cb, "qwen4 MTP draft");
    return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
}

double Qwen4Model::Impl::wait_mtp_step() {
    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)mtp.chain_cb;
    mtp.chain_cb = nil;
    if (cb == nil) return 0.0;
    while (cb.status < MTLCommandBufferStatusCompleted) {}
    MetalContext::check_command_buffer(cb, "qwen4 MTP draft");
    return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
}

// After a sampled verify call at pos (before its advance): the MTP layer again on verify rows [h_row0, h_row0 + rows)
// (main-model streams h, still the verify's), row j with its real next token next_tokens[j - h_row0], at RoPE positions
// pos + h_row0..; it rewrites their MTP KV rows. The last row's streams to hpend and its MTP streams to hlast, then the
// draft head (mtp.argmax). Before the verify's commit is recorded. Returns GPU ms.
double Qwen4Model::Impl::run_mtp_rows(uint32_t h_row0, uint32_t rows, const int* next_tokens) {
    Mtp& T = mtp;
    const uint32_t row = dims.HC * dims.D;
    embed.gather_f32(next_tokens, static_cast<int>(rows), static_cast<float*>([(id<MTLBuffer>)T.e contents]));
    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer();
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    br.encode_copy_f32(enc, h, size_t(h_row0) * row * 4u, T.hin, 0, rows * row);
    q4m::barrier(enc);
    encode_mtp_layer(enc, rows, static_cast<uint32_t>(pos) + h_row0, 0);
    q4m::barrier(enc);
    br.encode_copy_f32(enc, T.h, size_t(rows - 1u) * row * 4u, T.hlast, 0, row);
    br.encode_copy_f32(enc, h, size_t(h_row0 + rows - 1u) * row * 4u, T.hpend, 0, row);
    q4m::barrier(enc);
    encode_draft_head(enc);
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    MetalContext::check_command_buffer(cb, "qwen4 MTP rows");
    return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
}

// After the last command buffer of a call: the next round's first draft (a verify's guess is its row n's argmax: the
// caller sets it).
void Qwen4Model::Impl::mtp_after(bool last, bool verify) {
    if (!mtp.on || !(last || verify)) return;
    mtp.d1 = static_cast<int>(*static_cast<const uint32_t*>([(id<MTLBuffer>)mtp.argmax contents]));
    mtp.c1 = draft_conf();
    if (!verify) mtp.guess = static_cast<int>(*static_cast<const uint32_t*>([(id<MTLBuffer>)argmax contents]));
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
    I.prefill_cancelled = false;
    const int old_pos = I.pos;
    if (I.df.on) {
        I.flush_df_pending_commit();
        I.df.prefill_keep_from = std::max(0, old_pos + n_tokens - I.df.engine->config().sliding_window);
    }
    const bool mtp_pend_row = I.mtp.on && (I.mtp.pend == 1 || (I.mtp.pend == 2 && tokens[0] != I.mtp.guess));
    const int mtp_start = mtp_pend_row ? (old_pos - 1) : old_pos;
    OnUnwind on_fail([&]() { I.fail_reset(); });
    I.prepare_kv_write(old_pos, n_tokens, /*is_mtp=*/false);
    if (I.mtp.on) I.prepare_kv_write(mtp_start, old_pos + n_tokens - mtp_start, /*is_mtp=*/true);
    const char* prof_env = std::getenv("MOMETAL_QWEN4_PROFILE");
    I.prof_on = prof_env != nullptr;
    I.prof_verify = prof_env != nullptr && std::string(prof_env) == "2";
    std::fill(std::begin(I.prof_ms), std::end(I.prof_ms), 0.0);
    // With the ANE loaded, prefill runs two chunks at a time (run_pair) while at least ane_min tokens remain; the layer
    // activation dump and the stage profile run on the GPU only.
    const bool use_ane = I.ane != nullptr && !I.loop_ple_in_core && I.dump.n_slots == 0 && !I.prof_on &&
                         std::getenv("MOMETAL_QWEN4_CHUNK") == nullptr;
    int done = 0;
    for (; done < n_tokens;) {
        if (done > 0 && I.prefill_cancel_fn && I.prefill_cancel_fn()) {
            I.prefill_cancelled = true;
            break;
        }
        const int rem = n_tokens - done;
        if (use_ane && I.ane->has_out() && rem >= 3072) {
            const int R = I.ane->rows();
            const int max_sub = std::max(1, chunk / R);
            const int max_c = std::min(chunk, max_sub * R);
            const int triple = std::min(rem, 3 * max_c);
            const int total_sub = (triple + R - 1) / R;
            const int s0 = std::min(max_sub, (total_sub + 2) / 3);
            const int s1 = std::min(max_sub, (total_sub - s0 + 1) / 2);
            const int M0 = std::min(max_c, std::min(triple - 2, s0 * R));
            const int M1 = std::min(max_c, std::min(triple - M0 - 1, s1 * R));
            const int M2 = triple - M0 - M1;
            I.run_triple(tokens + done, static_cast<uint32_t>(M0), static_cast<uint32_t>(M1), static_cast<uint32_t>(M2),
                         done + triple == n_tokens, &gpu_ms);
            done += triple;
            I.pos += triple;
            I.dump.call_done = static_cast<uint32_t>(done);
            continue;
        }
        if (use_ane && rem >= I.ane_min) {
            const int pair = std::min(rem, 2 * chunk);
            const int MA = (pair + 1) / 2, MB = pair - MA;
            I.run_pair(tokens + done, static_cast<uint32_t>(MA), static_cast<uint32_t>(MB), done + pair == n_tokens, &gpu_ms);
            done += pair;
            I.pos += pair;
            I.dump.call_done = static_cast<uint32_t>(done);
            continue;
        }
        const int M = std::min(rem, chunk);
        I.run_chunk(tokens + done, static_cast<uint32_t>(M), done + M == n_tokens, &gpu_ms);
        done += M;
        I.pos += M;
        I.dump.call_done = static_cast<uint32_t>(done);
    }
    if (I.prefill_cancelled) {
        if (I.df.on && I.df.kv_len < I.pos) {
            I.df.kv_len = I.pos;
            I.df.ring_valid_from = I.pos;
        }
        if (done > 0) {
            I.push_history(tokens, static_cast<size_t>(done), /*reset_cursor=*/true);
            I.kv_pool.commit_tokens(I.active_kv_pages, old_pos, tokens, done, 0, 0);
            I.kv_pool.truncate_seq(I.active_kv_pages, old_pos + done);
            I.sync_page_table_gpu(false, static_cast<size_t>(old_pos >> RadixKvPool::PAGE_SHIFT));
            if (I.mtp.on) {
                const int mtp_done_end = (I.mtp.pend == 2) ? (old_pos + done) : std::max(0, old_pos + done - 1);
                if (mtp_done_end > mtp_start) {
                    I.mtp_pool.commit_tokens(I.mtp_kv_pages, mtp_start, I.token_history.data() + mtp_start,
                                             mtp_done_end - mtp_start, 0, 0);
                }
                I.mtp_pool.truncate_seq(I.mtp_kv_pages, mtp_done_end);
                I.sync_page_table_gpu(true, static_cast<size_t>(std::max(0, mtp_start) >> RadixKvPool::PAGE_SHIFT));
            }
        } else {
            I.kv_pool.truncate_seq(I.active_kv_pages, old_pos);
            I.sync_page_table_gpu(false);
            if (I.mtp.on) {
                const int mtp_valid = (I.mtp.pend == 2) ? old_pos : std::max(0, old_pos - 1);
                I.mtp_pool.truncate_seq(I.mtp_kv_pages, mtp_valid);
                I.sync_page_table_gpu(true);
            }
        }
        if (stats != nullptr) {
            stats->gpu_ms += gpu_ms;
            stats->tokens_processed += done;
        }
        return nullptr;
    }
    I.push_history(tokens, static_cast<size_t>(n_tokens), /*reset_cursor=*/(n_tokens > 1));
    I.kv_pool.commit_tokens(I.active_kv_pages, old_pos, tokens, n_tokens, 0, 0);
    I.kv_pool.truncate_seq(I.active_kv_pages, old_pos + n_tokens);
    I.sync_page_table_gpu(false, static_cast<size_t>(old_pos >> RadixKvPool::PAGE_SHIFT));
    if (I.mtp.on) {
        const int mtp_end = (I.mtp.pend == 2) ? (old_pos + n_tokens) : std::max(0, old_pos + n_tokens - 1);
        if (mtp_end > mtp_start) {
            I.mtp_pool.commit_tokens(I.mtp_kv_pages, mtp_start, I.token_history.data() + mtp_start,
                                     mtp_end - mtp_start, 0, 0);
        }
        I.mtp_pool.truncate_seq(I.mtp_kv_pages, mtp_end);
        I.sync_page_table_gpu(true, static_cast<size_t>(std::max(0, mtp_start) >> RadixKvPool::PAGE_SHIFT));
    }
    if (I.prof_on) {
        static const char* names[Impl::kProfCount] = {"commit", "tile", "ple", "loop", "hc mix", "gdn", "attn", "hc inject", "moe", "head", "mtp"};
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
    struct SkipGuard {
        bool& flag;
        explicit SkipGuard(bool& f) : flag(f) { flag = true; }
        ~SkipGuard() { flag = false; }
    } guard(impl_->skip_logits_next);
    int am = -1;
    forward(&token, 1, &am, stats);
    return am;
}

std::string Qwen4Model::mtp_cache_dir(const std::string& model_dir) {
    namespace fs = std::filesystem;
    std::string m = model_dir;
    while (m.size() > 1 && m.back() == '/') m.pop_back();
    const fs::path p(m);
    std::string name = p.filename().string();
    // A hub snapshot: .../models--<org>--<name>/snapshots/<revision>
    if (p.has_parent_path() && p.parent_path().filename() == "snapshots") {
        const std::string repo = p.parent_path().parent_path().filename().string();
        const size_t k = repo.rfind("--");
        if (repo.rfind("models--", 0) == 0 && k != std::string::npos) name = repo.substr(k + 2);
    }
    const char* home = std::getenv("HOME");
    if (home == nullptr || name.empty()) return "";
    return std::string(home) + "/.cache/mometal/mtp/" + name;
}

std::string Qwen4Model::find_mtp(const std::string& model_dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    std::string m = model_dir;
    while (m.size() > 1 && m.back() == '/') m.pop_back();
    if (fs::is_regular_file(m + "/model-mtp.safetensors", ec)) return m + "/model-mtp.safetensors";
    if (fs::is_directory(m + "-mtp", ec)) return m + "-mtp";
    const std::string c = mtp_cache_dir(model_dir);
    if (!c.empty() && fs::is_regular_file(c + "/model-mtp.safetensors", ec)) return c;
    return "";
}

std::string Qwen4Model::find_dflash(const std::string& model_dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    auto is_valid = [&](const fs::path& dir) -> bool {
        if (!fs::is_directory(dir, ec) || ec) return false;
        const fs::path cfg_p = dir / "config.json";
        if (!fs::is_regular_file(cfg_p, ec) || ec) return false;
        bool has_st = false;
        for (const auto& entry : fs::directory_iterator(dir, ec)) {
            if (ec) break;
            if (entry.path().extension() == ".safetensors") { has_st = true; break; }
        }
        if (!has_st) return false;
        try {
            const Json j = parse_json(read_file_to_string(cfg_p.string()));
            if (!j.is_object()) return false;
            const Json& mc = (j.contains("model_config") && j["model_config"].is_object()) ? j["model_config"] : j;
            const int h = static_cast<int>(mc.contains("hidden_size") && mc["hidden_size"].is_number()
                                               ? mc["hidden_size"].as_int(0)
                                               : (j.contains("hidden_size") && j["hidden_size"].is_number() ? j["hidden_size"].as_int(0) : 0));
            if (h != 2048) return false;
            return j.contains("dflash_config") || j.contains("target_layer_ids") || mc.contains("target_layer_ids");
        } catch (...) {
            return false;
        }
    };
    auto newest_snapshot = [&](const fs::path& snap_root) -> std::string {
        if (!fs::is_directory(snap_root, ec) || ec) return "";
        std::vector<std::pair<fs::file_time_type, fs::path>> cands;
        for (const auto& e : fs::directory_iterator(snap_root, ec)) {
            if (ec) break;
            if (is_valid(e.path())) {
                std::error_code tec;
                auto t = fs::last_write_time(e.path(), tec);
                cands.push_back({tec ? fs::file_time_type::min() : t, e.path()});
            }
        }
        std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        return cands.empty() ? "" : cands.front().second.string();
    };
    std::string m = model_dir;
    while (m.size() > 1 && m.back() == '/') m.pop_back();
    if (is_valid(fs::path(m) / "dflash")) return (fs::path(m) / "dflash").string();
    if (is_valid(fs::path(m + "-dflash"))) return m + "-dflash";
    if (const char* home = std::getenv("HOME")) {
        const fs::path h(home);
        for (const fs::path& p : {h / "models" / "Qwen4-35B-A3B-Dflash2",
                                  h / "models" / "Qwen4-35B-A3B-DFlash2"}) {
            if (is_valid(p)) return p.string();
        }
        const std::string snap = newest_snapshot(h / ".cache" / "huggingface" / "hub" / "models--RadixArk--Qwen4-35B-A3B-Dflash2" / "snapshots");
        if (!snap.empty()) return snap;
    }
    return "";
}

std::string Qwen4Model::find_loop(const std::string& model_dir, int desired_depth) {
    return q4m::LoopAdapter::find_loop(model_dir, desired_depth);
}

int Qwen4Model::loop_passes() const { return impl_->loop.active() ? impl_->loop.config().num_passes : 1; }

bool Qwen4Model::has_mtp() const { return impl_->mtp.on || impl_->df.on; }
int Qwen4Model::mtp_depth() const {
    if (impl_->df.on && impl_->df.engine) return impl_->df.engine->config().block_size - 1;
    return impl_->mtp.on ? impl_->mtp.depth : 0;
}
void Qwen4Model::set_max_spec_tokens(int max_tokens) { impl_->mtp.max_spec = max_tokens; }
void Qwen4Model::add_suffix_corpus(const int* tokens, int n_tokens) { impl_->suffix.add_repo_doc(tokens, n_tokens); }
bool Qwen4Model::ane_prefill() const { return impl_->ane != nullptr; }

// One round: k draft tokens (the first from the last call's MTP pass when it ran with this anchor, else from one MTP
// step on the pending row; the rest one MTP row each, chained on the previous step's output streams; drafting stops
// early at an unlikely draft, see Mtp::tau), one verify call of the main model on [anchor, drafts] (k + 1 rows, each
// with the bits of a one-token step) that also runs the MTP pass for the next round, acceptance, and the commit of the
// accepted rows recorded at the start of the next command buffer.
void Qwen4Model::forward_mtp_greedy(int anchor_token, std::vector<int>& out_tokens, StepStats* stats) {
    if (impl_->df.on) { dflash_round(anchor_token, nullptr, out_tokens, stats); return; }
    mtp_round(anchor_token, nullptr, out_tokens, stats);
}

bool Qwen4Model::supports_mtp_sampled() const { return impl_->mtp.on || impl_->df.on; }

void Qwen4Model::forward_mtp_sampled(int anchor_token, Sampler& sampler, std::vector<int>& out_tokens, StepStats* stats) {
    if (impl_->df.on) { dflash_round(anchor_token, &sampler, out_tokens, stats); return; }
    mtp_round(anchor_token, &sampler, out_tokens, stats);
}

void Qwen4Model::dflash_round(int anchor_token, Sampler* sampler, std::vector<int>& out_tokens, StepStats* stats) {
    Impl& I = *impl_;
    Impl::Df& D = I.df;
    const DFlashConfig& c = D.engine->config();
    const int V = I.info.vocab_size;
    auto one_step = [&](StepStats* st) {
        if (sampler == nullptr) {
            out_tokens.push_back(forward_greedy(anchor_token, st));
        } else {
            const float* lg = forward(&anchor_token, 1, nullptr, st);
            out_tokens.push_back(sampler->sample(lg, V));
        }
    };
    if (anchor_token < 0 || anchor_token >= V)
        throw std::invalid_argument("qwen4: token id " + std::to_string(anchor_token) + " outside the vocabulary");
    const int B = c.block_size, P = B - 1;
    int spec_cap_k = std::min(static_cast<int>(q4m::Branches::kVerifyRows) - 1, I.ctx_limit - I.pos - 1);
    if (I.mtp.max_spec > 0) spec_cap_k = std::min(spec_cap_k, I.mtp.max_spec - 1);
    const int df_max_k = std::min(P, spec_cap_k);
    if (df_max_k <= 0) {
        one_step(stats);
        return;
    }
    OnUnwind on_fail([&]() { I.fail_reset(); });
    const int old_pos = I.pos;
    const bool is_greedy = (sampler == nullptr || sampler->is_greedy());
    double ms = 0.0;
    static const bool trace = std::getenv("MOMETAL_QWEN4_MTP_TRACE") != nullptr;
    const auto w0 = std::chrono::steady_clock::now();

    // 1. Suffix-cache fast path: when an unambiguous prompt/session/repo continuation matches, verify it
    // directly and skip the DFlash 2 draft CB (run_chunk flushes df.pending_commit before capturing new hiddens).
    bool used_pld = false;
    bool from_suffix_stream = false;
    std::vector<int> vt;
    vt.reserve(static_cast<size_t>(spec_cap_k + 1));
    vt.push_back(anchor_token);

    if (I.pld_enabled && spec_cap_k >= 2 && I.token_history.size() >= 2u) {
        const int pld_cap = is_greedy
                                ? (I.suffix_streak >= 2 ? 31 : (I.suffix_streak >= 1 ? 15 : 7))
                                : 7;
        const int pld_max_k = std::min(spec_cap_k, pld_cap);
        if (D.suffix_pos < D.suffix_len && anchor_token == D.suffix_expect_anchor &&
            (D.suffix_len - D.suffix_pos) >= 2) {
            const int take = std::min(pld_max_k, D.suffix_len - D.suffix_pos);
            for (int j = 0; j < take; ++j) {
                const int tok = D.suffix_buf[D.suffix_pos + j];
                if (tok < 0 || tok >= V) break;
                vt.push_back(tok);
            }
            if (vt.size() >= 3u) {
                used_pld = true;
                from_suffix_stream = true;
            } else {
                vt.resize(1);
                D.suffix_pos = D.suffix_len = 0;
                D.suffix_expect_anchor = -1;
            }
        } else {
            D.suffix_pos = D.suffix_len = 0;
            D.suffix_expect_anchor = -1;
            if (I.suffix.compact_epoch() != I.suffix_compact_epoch) {
                I.suffix_compact_epoch = I.suffix.compact_epoch();
                if (I.suffix_from_sess) I.suffix_cursor = -1;
            }
            const SuffixResult sr0 = I.suffix.lookup(
                I.token_history, anchor_token, /*mtp_d1=*/-1, SuffixBranch::MAX_CONT,
                I.suffix_cursor, I.suffix_from_sess);
            if (sr0.n_branches >= 1) {
                const SuffixBranch& top = sr0.b[0];
                const bool cur_near = (I.suffix_cursor >= 0 && top.from_session == I.suffix_from_sess &&
                                       top.best_pos >= I.suffix_cursor - 8 && top.best_pos <= I.suffix_cursor + 96);
                const bool unambiguous = (sr0.n_branches == 1) || cur_near ||
                                         (top.match_len >= 6 && top.match_len >= sr0.b[1].match_len + 2);
                const int min_match = top.from_session ? 4 : 8;
                const int min_cont  = (top.match_len >= 6) ? 3 : 4;
                if (unambiguous && top.match_len >= min_match && top.cont_len >= min_cont) {
                    D.suffix_len = std::min(top.cont_len, SuffixBranch::MAX_CONT);
                    std::memcpy(D.suffix_buf, top.cont, static_cast<size_t>(D.suffix_len) * sizeof(int));
                    D.suffix_pos = 0;
                    D.suffix_expect_anchor = anchor_token;
                    I.suffix_cursor = top.best_pos - 1;
                    I.suffix_from_sess = top.from_session;
                    I.suffix_stale_steps = 0;
                    const int take = std::min(pld_max_k, D.suffix_len);
                    for (int j = 0; j < take; ++j) {
                        const int tok = D.suffix_buf[j];
                        if (tok < 0 || tok >= V) break;
                        vt.push_back(tok);
                    }
                    if (vt.size() >= 3u) {
                        used_pld = true;
                        from_suffix_stream = true;
                    } else {
                        vt.resize(1);
                        D.suffix_pos = D.suffix_len = 0;
                        D.suffix_expect_anchor = -1;
                    }
                }
            }
        }
    } else {
        D.suffix_pos = D.suffix_len = 0;
        D.suffix_expect_anchor = -1;
    }

    if (!used_pld) {
        // 1b. Gather [anchor, MASK, ..., MASK] on CPU and run the DFlash 2 draft + candidate selection in one CB.
        int df_in[32];
        df_in[0] = anchor_token;
        for (int j = 1; j < B; ++j) df_in[j] = c.mask_token_id;
        I.embed.gather_f32(df_in, B, static_cast<float*>([(id<MTLBuffer>)D.buf_h contents]));
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)I.ctx.new_unretained_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            I.encode_df_draft_step(enc, old_pos, anchor_token, sampler);
            [enc endEncoding];
            [cb commit];
            while (cb.status < MTLCommandBufferStatusCompleted) {}
            MetalContext::check_command_buffer(cb, "qwen4 DFlash draft");
            ms += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }

        vt.resize(static_cast<size_t>(df_max_k + 1));
        float draft_confs[8] = {1, 1, 1, 1, 1, 1, 1, 1};
        bool have_confs = false;
        if (D.engine->has_gpu_codebooks() && D.pso_dfr[kgen::DFR_CAND_SELECT] != nil) {
            const int* dids = static_cast<const int*>([(id<MTLBuffer>)D.buf_draft_ids contents]);
            for (int j = 1; j <= df_max_k; ++j) {
                const int tok = dids[j];
                vt[static_cast<size_t>(j)] = (tok >= 0 && tok < V) ? tok : 0;
            }
            const DraftDist* dds = static_cast<const DraftDist*>([(id<MTLBuffer>)D.buf_draft_dists contents]);
            for (int j = 0; j < df_max_k && j < 8; ++j) {
                draft_confs[j] = is_greedy ? dds[j].q_top1 : (0.5f * dds[j].q_top1 + 0.5f * dds[j].sampled_q);
            }
            have_confs = true;
        } else {
            std::vector<int> cpu_ids(static_cast<size_t>(P), 0);
            const auto* cands = static_cast<const LogitCand*>([(id<MTLBuffer>)D.buf_topk_out contents]);
            const auto* sel_h = static_cast<const uint16_t*>([(id<MTLBuffer>)D.buf_sel_h contents]);
            const uint8_t* seen_ptr = nullptr;
            size_t seen_len = 0;
            float rp = 1.0f, pp = 0.0f;
            if (sampler != nullptr) {
                const SamplerConfig& sc = sampler->config();
                rp = sc.repeat_penalty;
                pp = sc.presence_penalty;
                if (sampler->has_penalties() && D.buf_seen_mask != nil) {
                    I.sync_df_seen_mask(sampler);
                    seen_ptr = static_cast<const uint8_t*>([(id<MTLBuffer>)D.buf_seen_mask contents]);
                    seen_len = static_cast<size_t>(V);
                }
            }
            if (is_greedy) {
                D.engine->select_greedy(anchor_token, cands, sel_h, cpu_ids.data(), rp, pp, seen_ptr, seen_len,
                                        static_cast<int>(D.sel_top_k));
            } else {
                const SamplerConfig& sc = sampler->config();
                auto* dds = static_cast<DraftDist*>([(id<MTLBuffer>)D.buf_draft_dists contents]);
                D.engine->select_sampled(anchor_token, cands, sel_h, sc.temperature, sampler->next_seed(), cpu_ids.data(), dds,
                                         sc.top_k, sc.top_p, rp, pp, seen_ptr, seen_len, static_cast<int>(D.sel_top_k));
                for (int j = 0; j < df_max_k && j < 8; ++j)
                    draft_confs[j] = 0.5f * dds[j].q_top1 + 0.5f * dds[j].sampled_q;
                have_confs = true;
            }
            for (int j = 1; j <= df_max_k; ++j) {
                const int tok = cpu_ids[static_cast<size_t>(j - 1)];
                vt[static_cast<size_t>(j)] = (tok >= 0 && tok < V) ? tok : 0;
            }
        }
        // Bayes-optimal MoE-aware dynamic verify horizon: truncate low-survival tails where marginal MoE cost > E[tok].
        if (have_confs && D.dyn.enabled && df_max_k > 1) {
            const int opt_k = D.dyn.choose_k(df_max_k, draft_confs);
            vt.resize(static_cast<size_t>(opt_k + 1));
        }
        // Stash confidences for post-verify online Beta calibration (see step 4 below).
        std::memcpy(D.last_confs, draft_confs, sizeof(draft_confs));
        D.last_have_confs = have_confs;
    } else {
        D.last_have_confs = false;
    }
    const double draft_gpu = ms;
    const auto w1 = std::chrono::steady_clock::now();

    // 2. Verify M = k + 1 tokens in one target forward (fuses previous GDN tape flush and captures target hiddens).
    const int k = static_cast<int>(vt.size()) - 1;
    const uint32_t M = static_cast<uint32_t>(k + 1);
    I.prepare_kv_write(old_pos, static_cast<int>(M), /*is_mtp=*/false);
    const char* prof_env = std::getenv("MOMETAL_QWEN4_PROFILE");
    I.prof_on = prof_env != nullptr;
    I.prof_verify = prof_env != nullptr && std::string(prof_env) == "2";
    if (I.prof_verify) std::fill(std::begin(I.prof_ms), std::end(I.prof_ms), 0.0);
    const float v_margin = is_greedy ? 0.0f : sampler->compact_margin();
    const float v_rp = is_greedy ? 1.0f : sampler->config().repeat_penalty;
    I.run_chunk(vt.data(), M, true, &ms, /*verify=*/true, nullptr, /*write_vlogits=*/!is_greedy, v_margin, v_rp);
    if (I.prof_verify) {
        static const char* names[Impl::kProfCount] = {"commit", "tile", "ple", "loop", "hc mix", "gdn", "attn", "hc inject", "moe", "head", "mtp"};
        double sum = 0.0;
        std::fprintf(stderr, "[qwen4 profile verify] M=%u, GPU ms:", M);
        for (int kk = 0; kk < Impl::kProfCount; ++kk) { std::fprintf(stderr, " %s %.2f", names[kk], I.prof_ms[kk]); sum += I.prof_ms[kk]; }
        std::fprintf(stderr, " | sum %.2f\n", sum);
    }

    // 3. Exact lossless acceptance (greedy, optimal linear block verify with DraftDist, or deterministic PLD verify).
    int n = 0;
    bool hit_eos_stop = false;
    const std::vector<int>& eos = I.info.eos_token_ids;
    auto is_eos = [&](int tok) { return std::find(eos.begin(), eos.end(), tok) != eos.end(); };
    if (is_greedy) {
        const uint32_t* a = static_cast<const uint32_t*>([(id<MTLBuffer>)I.mtp.vargmax contents]);
        bool stopped = false;
        for (int j = 0; j < k; ++j) {
            const int tok = static_cast<int>(a[j]);
            out_tokens.push_back(tok);
            if (vt[static_cast<size_t>(j + 1)] != tok) {
                stopped = true;
                break;
            }
            if (is_eos(tok)) {
                hit_eos_stop = true;
                stopped = true;
                break;
            }
            ++n;
        }
        if (!stopped) {
            const int bonus = static_cast<int>(a[k]);
            out_tokens.push_back(bonus);
            if (is_eos(bonus)) hit_eos_stop = true;
        }
    } else if (!used_pld) {
        // Linear block verification (Sun et al. 2024, Algorithm 2) with GPU-compacted target candidates.
        const DraftDist* dds = static_cast<const DraftDist*>([(id<MTLBuffer>)D.buf_draft_dists contents]);
        const bool has_vc = (v_margin > 0.0f && I.mtp.vcands != nil && I.mtp.vcnt != nil &&
                             I.mtp.p_vc_clear != nil && I.mtp.p_vc_scan != nil);
        const LogitCand* all_cands = has_vc ? static_cast<const LogitCand*>([(id<MTLBuffer>)I.mtp.vcands contents]) : nullptr;
        const uint32_t* cand_cnts = has_vc ? static_cast<const uint32_t*>([(id<MTLBuffer>)I.mtp.vcnt contents]) : nullptr;
        bool need_full = (all_cands == nullptr || cand_cnts == nullptr);
        if (!need_full) {
            for (int j = 0; j <= k; ++j) {
                if (cand_cnts[j] == 0u || cand_cnts[j] > Impl::Mtp::kMaxVerifyCands) { need_full = true; break; }
            }
        }
        id tmp_lg = nil;
        const float* lg = need_full ? I.read_private_vlogits_tmp(static_cast<uint32_t>(k + 1), tmp_lg) : nullptr;
        const float* lg_rows[q4m::Branches::kVerifyRows]{};
        const LogitCand* gc_rows[q4m::Branches::kVerifyRows]{};
        for (int j = 0; j <= k; ++j) {
            lg_rows[j] = lg ? (lg + static_cast<size_t>(j) * V) : nullptr;
            gc_rows[j] = all_cands ? (all_cands + static_cast<size_t>(j) * Impl::Mtp::kMaxVerifyCands) : nullptr;
        }
        int eos_for_call = eos.empty() ? -1 : eos[0];
        for (int j = 0; j < k; ++j) {
            if (is_eos(vt[static_cast<size_t>(j + 1)])) {
                eos_for_call = vt[static_cast<size_t>(j + 1)];
                break;
            }
        }
        const LinearBlockVerifyResult lbr = sampler->verify_linear_block(
            k, vt.data() + 1, dds, lg ? lg_rows : nullptr, V,
            all_cands ? gc_rows : nullptr, cand_cnts,
            all_cands ? Impl::Mtp::kMaxVerifyCands : 0u,
            /*observe_tokens=*/true, eos_for_call);
        n = lbr.accepted_count;
        for (int j = 0; j < n; ++j) out_tokens.push_back(vt[static_cast<size_t>(j + 1)]);
        out_tokens.push_back(lbr.bonus_token);
        hit_eos_stop = lbr.stopped_at_eos || is_eos(lbr.bonus_token);
    } else {
        const bool has_vc = (v_margin > 0.0f && I.mtp.vcands != nil && I.mtp.vcnt != nil &&
                             I.mtp.p_vc_clear != nil && I.mtp.p_vc_scan != nil);
        const LogitCand* all_cands = has_vc ? static_cast<const LogitCand*>([(id<MTLBuffer>)I.mtp.vcands contents]) : nullptr;
        const uint32_t* cand_cnts = has_vc ? static_cast<const uint32_t*>([(id<MTLBuffer>)I.mtp.vcnt contents]) : nullptr;
        auto lazy_row_lg = [&](int row_idx) -> const float* {
            if (all_cands && cand_cnts && cand_cnts[row_idx] > 0u && cand_cnts[row_idx] <= Impl::Mtp::kMaxVerifyCands) return nullptr;
            return I.read_private_vlogits_row(static_cast<uint32_t>(row_idx));
        };
        bool stopped = false;
        for (; n < k; ++n) {
            const int d = vt[static_cast<size_t>(n + 1)];
            bool ok = false;
            const LogitCand* gc = all_cands ? (all_cands + static_cast<size_t>(n) * Impl::Mtp::kMaxVerifyCands) : nullptr;
            const uint32_t cnt = cand_cnts ? cand_cnts[n] : 0u;
            const int t = sampler->sample_or_accept_draft_dist(gc, cnt, all_cands ? Impl::Mtp::kMaxVerifyCands : 0u,
                                                               lazy_row_lg(n), V, d, nullptr, ok);
            out_tokens.push_back(t);
            if (!ok) {
                if (is_eos(t)) hit_eos_stop = true;
                stopped = true;
                break;
            }
            if (is_eos(d)) {
                hit_eos_stop = true;
                stopped = true;
                break;
            }
            sampler->observe(d);
        }
        if (!stopped) {
            const LogitCand* gc = all_cands ? (all_cands + static_cast<size_t>(k) * Impl::Mtp::kMaxVerifyCands) : nullptr;
            const uint32_t cnt = cand_cnts ? cand_cnts[k] : 0u;
            const int bonus = gc ? sampler->sample_from_cands(gc, cnt, Impl::Mtp::kMaxVerifyCands, lazy_row_lg(k), V)
                                 : sampler->sample(lazy_row_lg(k), V);
            out_tokens.push_back(bonus);
            if (is_eos(bonus)) hit_eos_stop = true;
        }
    }

    const int bonus_tok = out_tokens.back();
    if (from_suffix_stream && n == k && !hit_eos_stop && !is_eos(bonus_tok) &&
        (D.suffix_pos + k) < D.suffix_len && bonus_tok == D.suffix_buf[D.suffix_pos + k]) {
        D.suffix_pos += k + 1;
        D.suffix_expect_anchor = bonus_tok;
    } else {
        D.suffix_pos = 0;
        D.suffix_len = 0;
        D.suffix_expect_anchor = -1;
    }

    if (used_pld) {
        if (n > 0) {
            if (I.suffix_cursor >= 0) {
                I.suffix_cursor += static_cast<int32_t>(n + 1);
                I.suffix_stale_steps = 0;
            }
            if (n == k) I.suffix_streak = std::min(I.suffix_streak + 1, 4);
            else if (n >= 4) I.suffix_streak = std::max(1, I.suffix_streak);
            else I.suffix_streak = 0;
        } else {
            I.suffix_cursor = -1;
            I.suffix_streak = 0;
            I.suffix_stale_steps = 0;
        }
    } else {
        I.suffix_streak = 0;
        if (I.suffix_cursor >= 0 && ++I.suffix_stale_steps >= 4) {
            I.suffix_cursor = -1;
            I.suffix_stale_steps = 0;
        }
    }

    const auto w2 = std::chrono::steady_clock::now();
    const double draft_wall_ms = std::chrono::duration<double, std::milli>(w1 - w0).count();
    const double verify_wall_ms = std::chrono::duration<double, std::milli>(w2 - w1).count();
    if (!used_pld && D.last_have_confs) {
        D.dyn.observe(k, n, D.last_confs);
    }
    if (trace) {
        std::fprintf(stderr, "[dflash] pos %d k %d accepted %d%s | draft wall %.3f gpu %.3f | verify wall %.3f gpu %.3f enc %.3f ms\n",
                     old_pos, k, n, used_pld ? " [pld]" : "", draft_wall_ms, draft_gpu,
                     verify_wall_ms, ms - draft_gpu, I.enc_ms);
    }

    for (auto& p : I.ples) p->keep(static_cast<uint32_t>(n + 1));
    D.note(vt.data(), static_cast<size_t>(n + 1));
    I.push_history(vt.data(), static_cast<size_t>(n + 1), /*reset_cursor=*/false);
    I.mtp.commit = true;
    I.mtp.keep = static_cast<uint32_t>(n + 1);
    I.mtp.vM = M;
    D.pending_commit = n + 1;
    D.pending_pos = old_pos;
    I.pos += n + 1;
    I.kv_pool.commit_tokens(I.active_kv_pages, old_pos, vt.data(), n + 1, 0, 0);
    I.kv_pool.truncate_seq(I.active_kv_pages, old_pos + n + 1);
    I.sync_page_table_gpu(false, static_cast<size_t>(old_pos >> RadixKvPool::PAGE_SHIFT));
    if (stats != nullptr) {
        stats->gpu_ms += ms;
        stats->tokens_processed += n + 1;
        stats->mtp_drafted += k;
        stats->mtp_accepted += n;
        if (used_pld) stats->pld_hits += 1;
    }
}

void Qwen4Model::mtp_round(int anchor_token, Sampler* sampler, std::vector<int>& out_tokens, StepStats* stats) {
    Impl& I = *impl_;
    Impl::Mtp& T = I.mtp;
    const int V = I.info.vocab_size;
    auto one_step = [&](StepStats* st) {   // a plain one-token step (which drafts for the next round)
        if (sampler == nullptr) {
            out_tokens.push_back(forward_greedy(anchor_token, st));
        } else {
            const float* lg = forward(&anchor_token, 1, nullptr, st);
            out_tokens.push_back(sampler->sample(lg, V));
        }
    };
    if (anchor_token < 0 || anchor_token >= V)
        throw std::invalid_argument("qwen4: token id " + std::to_string(anchor_token) + " outside the vocabulary");
    int max_k = T.on ? static_cast<int>(q4m::Branches::kVerifyRows) - 1 : 0;
    if (T.max_spec > 0) max_k = std::min(max_k, T.max_spec - 1);
    max_k = std::min(max_k, I.ctx_limit - I.pos - 1);
    int k = std::min(T.on ? T.depth : 0, max_k);
    if (max_k <= 0 || k <= 0 || T.pend == 0) {
        one_step(stats);
        return;
    }
    OnUnwind on_fail([&]() { I.fail_reset(); });
    const int old_pos = I.pos;
    double ms = 0.0;
    static const bool trace = std::getenv("MOMETAL_QWEN4_MTP_TRACE") != nullptr;
    const auto w0 = std::chrono::steady_clock::now();
    std::vector<int> vt{anchor_token};   // the verify call's tokens: anchor, then the drafts
    std::vector<float> conf;
    auto draft = [&]() { return static_cast<int>(*static_cast<const uint32_t*>([(id<MTLBuffer>)T.argmax contents])); };
    if (T.pend == 2 && T.guess == anchor_token) {
        vt.push_back(T.d1);
        conf.push_back(T.c1);
    } else {   // the pending row with the real next token
        I.prepare_kv_write(old_pos - 1, 1, /*is_mtp=*/true);
        ms += I.run_mtp_step(static_cast<uint32_t>(old_pos - 1), anchor_token, /*from_pend=*/true);
        I.mtp_pool.commit_tokens(I.mtp_kv_pages, old_pos - 1, &anchor_token, 1, 0, 0);
        I.sync_page_table_gpu(true, static_cast<size_t>((old_pos - 1) >> RadixKvPool::PAGE_SHIFT));
        vt.push_back(draft());
        conf.push_back(I.draft_conf());
        T.pend = 2;
        T.guess = anchor_token;
        T.d1 = vt.back();
        T.c1 = conf.back();
    }
    float p_all = conf.back();
    bool used_pld = false;
    SuffixResult sr{};
    if (I.pld_enabled && max_k >= 2 && I.token_history.size() >= 2u) {
        sr = I.suffix.lookup(I.token_history, anchor_token, vt[1], max_k, I.suffix_cursor, I.suffix_from_sess);
        if (sr.n_branches >= 1 && sr.b[0].cont_len >= 2) {
            const SuffixBranch& sb = sr.b[0];
            const bool greedy = (sampler == nullptr);
            const bool agrees = (sb.cont[0] == vt[1]);
            const bool long_ctx = (I.token_history.size() >= 4096u && I.suffix_cursor < 0);
            const bool hybrid_hit =
                agrees &&
                (greedy ? (long_ctx ? (sb.match_len >= 5 || (sb.match_len >= 4 && p_all >= 0.80f))
                                    : (sb.match_len >= 4 || (sb.match_len >= 3 && sb.count >= 2)))
                        : ((sb.match_len >= 4 && p_all >= 0.70f) || (sb.from_session && sb.match_len >= 5)));
            const bool strong_override =
                !agrees &&
                (greedy ? (sb.cont_len >= 3 &&
                           ((p_all < 0.85f || I.suffix_streak > 0)
                                ? (long_ctx ? (sb.match_len >= 6) : (sb.match_len >= 5 || (sb.match_len >= 4 && sb.count >= 2)))
                                : (sb.match_len >= 8)))
                        : (sb.cont_len >= 4 && sb.from_session && sb.match_len >= 6));
            if (hybrid_hit || strong_override) {
                int cap = (sampler == nullptr)
                              ? (I.suffix_streak >= 2 ? 31 : (I.suffix_streak >= 1 ? 15 : 7))
                              : 7;
                if (sb.match_len <= 3) cap = std::min(cap, 3);
                else if (sb.match_len == 4 && sb.count < 2 && I.suffix_cursor < 0) cap = std::min(cap, 5);
                const int take = std::min({cap, sb.cont_len, max_k});
                vt.resize(1);
                for (int j = 0; j < take; ++j) {
                    const int tok = sb.cont[j];
                    if (tok < 0 || tok >= V) break;
                    vt.push_back(tok);
                }
                if (vt.size() >= 3u) used_pld = true;
                else {
                    vt.resize(1);
                    vt.push_back(T.d1);
                }
            }
        }
    }
    if (!used_pld && T.bs && p_all < T.tau) {   // an unlikely first draft: a one-token step
        StepStats st{};
        one_step(&st);
        if (stats != nullptr) {
            stats->gpu_ms += ms + st.gpu_ms;
            stats->tokens_processed += st.tokens_processed;
        }
        return;
    }
    // Depth 2 (Mtp::tau2): the second draft's step overlaps the recording of the verify call.
    const bool overlap = !used_pld && (k == 2) && !(T.bs && p_all < T.tau2);
    if (!used_pld && k == 2 && !overlap) k = 1;
    for (int j = 2; j <= k && !overlap && !used_pld; ++j) {
        const int mp = old_pos - 2 + j;
        I.prepare_kv_write(mp, 1, /*is_mtp=*/true);
        ms += I.run_mtp_step(static_cast<uint32_t>(mp), vt.back(), /*from_pend=*/false);
        const float c = I.draft_conf();
        if (T.bs && p_all * c < T.tau) break;   // the chain step's MTP KV row is rewritten before it is read
        p_all *= c;
        vt.push_back(draft());
        conf.push_back(c);
    }
    std::function<void()> fill_last;
    uint32_t* dt = static_cast<uint32_t*>([(id<MTLBuffer>)T.dtok contents]);
    if (overlap) {
        // Reserve all 3 MTP KV slots before submitting the async chain step so we never mutate buf_mtp_pt/slab tables while chain_cb runs.
        I.prepare_kv_write(old_pos, 3, /*is_mtp=*/true);
        I.run_mtp_step(static_cast<uint32_t>(old_pos), vt.back(), /*from_pend=*/false, /*wait=*/false);
        vt.push_back(vt.back());   // a stand-in for the second draft until its step is done
        fill_last = [&]() {
            ms += I.wait_mtp_step();
            const int d2 = draft();
            conf.push_back(I.draft_conf());
            vt[2] = d2;
            dt[1] = static_cast<uint32_t>(d2);
            I.embed.gather_f32(&d2, 1, static_cast<float*>([(id<MTLBuffer>)I.e contents]) + size_t(2) * I.dims.D);
            for (auto& p : I.ples) p->refill_last(vt.data(), 3u);
        };
    }
    k = static_cast<int>(vt.size()) - 1;
    const uint32_t M = static_cast<uint32_t>(k + 1);
    for (int j = 0; j < k; ++j) dt[j] = static_cast<uint32_t>(vt[static_cast<size_t>(j) + 1]);
    I.prepare_kv_write(old_pos, static_cast<int>(M), /*is_mtp=*/false);
    if (!overlap) I.prepare_kv_write(old_pos, static_cast<int>(M), /*is_mtp=*/true);
    const double draft_gpu = ms;
    const auto w1 = std::chrono::steady_clock::now();
    const char* prof_env = std::getenv("MOMETAL_QWEN4_PROFILE");
    I.prof_on = prof_env != nullptr;
    I.prof_verify = prof_env != nullptr && std::string(prof_env) == "2";
    if (I.prof_verify) std::fill(std::begin(I.prof_ms), std::end(I.prof_ms), 0.0);
    const float v_margin = (sampler != nullptr && !sampler->is_greedy()) ? sampler->compact_margin() : 0.0f;
    const float v_rp = (sampler != nullptr) ? sampler->config().repeat_penalty : 1.0f;
    I.run_chunk(vt.data(), M, true, &ms, /*verify=*/true, fill_last, /*write_vlogits=*/(sampler != nullptr), v_margin, v_rp);
    if (I.prof_verify) {
        static const char* names[Impl::kProfCount] = {"commit", "tile", "ple", "loop", "hc mix", "gdn", "attn", "hc inject", "moe", "head", "mtp"};
        double sum = 0.0;
        std::fprintf(stderr, "[qwen4 profile verify] M=%u, GPU ms:", M);
        for (int kk = 0; kk < Impl::kProfCount; ++kk) { std::fprintf(stderr, " %s %.2f", names[kk], I.prof_ms[kk]); sum += I.prof_ms[kk]; }
        std::fprintf(stderr, " | sum %.2f\n", sum);
    }
    const uint32_t* a = static_cast<const uint32_t*>([(id<MTLBuffer>)T.vargmax contents]);
    const uint32_t n_gpu = *static_cast<const uint32_t*>([(id<MTLBuffer>)T.nacc contents]);   // the greedy count
    int n = 0;
    uint32_t fix_rows = 0;   // sampled: MTP rows run again with their real next tokens (run_mtp_rows)
    if (sampler == nullptr) {
        const std::vector<int>& eos = I.info.eos_token_ids;
        uint32_t n_raw = 0;
        while (n_raw < static_cast<uint32_t>(k) && vt[n_raw + 1u] == static_cast<int>(a[n_raw])) ++n_raw;
        if (n_gpu != n_raw) throw std::logic_error("qwen4: the GPU and the CPU disagree on the accepted draft count");
        bool hit_eos = false;
        for (uint32_t j = 0; j < n_raw; ++j) {
            const int tok = static_cast<int>(a[j]);
            out_tokens.push_back(tok);
            if (std::find(eos.begin(), eos.end(), tok) != eos.end()) {   // accepted EOS ends the round uncommitted
                hit_eos = true;
                break;
            }
            ++n;
        }
        if (!hit_eos) {
            out_tokens.push_back(static_cast<int>(a[n]));
            T.guess = static_cast<int>(a[n]);
        } else {
            // An accepted EOS draft was not committed (n < n_gpu): restore MTP's pending row to row n.
            I.prepare_kv_write(old_pos + n, 1, /*is_mtp=*/true);
            ms += I.run_mtp_rows(static_cast<uint32_t>(n), 1u, &out_tokens.back());
            fix_rows = 1u;
            T.pend = 2;
            T.guess = out_tokens.back();
            T.d1 = draft();
            T.c1 = I.draft_conf();
        }
    } else {
        const bool has_vc = (v_margin > 0.0f && T.vcands != nil && T.vcnt != nil &&
                             T.p_vc_clear != nil && T.p_vc_scan != nil);
        const LogitCand* all_cands = has_vc ? static_cast<const LogitCand*>([(id<MTLBuffer>)T.vcands contents]) : nullptr;
        const uint32_t* cand_cnts = has_vc ? static_cast<const uint32_t*>([(id<MTLBuffer>)T.vcnt contents]) : nullptr;
        auto lazy_mtp_row_lg = [&](int row_idx) -> const float* {
            if (all_cands && cand_cnts && cand_cnts[row_idx] > 0u && cand_cnts[row_idx] <= Impl::Mtp::kMaxVerifyCands) return nullptr;
            return I.read_private_vlogits_row(static_cast<uint32_t>(row_idx));
        };
        const std::vector<int>& eos = I.info.eos_token_ids;
        bool stopped = false;
        for (; n < k; ++n) {
            const int d = vt[static_cast<size_t>(n) + 1];
            bool ok = false;
            const LogitCand* gc = all_cands ? (all_cands + static_cast<size_t>(n) * Impl::Mtp::kMaxVerifyCands) : nullptr;
            const uint32_t cnt = cand_cnts ? cand_cnts[n] : 0u;
            const int t = sampler->sample_or_accept_draft_dist(gc, cnt, all_cands ? Impl::Mtp::kMaxVerifyCands : 0u,
                                                               lazy_mtp_row_lg(n), V, d, nullptr, ok);
            out_tokens.push_back(t);
            if (!ok) {
                stopped = true;
                break;
            }
            if (std::find(eos.begin(), eos.end(), d) != eos.end()) {   // an accepted EOS ends the round as its last token
                stopped = true;
                break;
            }
            sampler->observe(d);
        }
        if (!stopped) {
            const LogitCand* gc = all_cands ? (all_cands + static_cast<size_t>(k) * Impl::Mtp::kMaxVerifyCands) : nullptr;
            const uint32_t cnt = cand_cnts ? cand_cnts[k] : 0u;
            out_tokens.push_back(sampler->sample_from_cands(gc, cnt, all_cands ? Impl::Mtp::kMaxVerifyCands : 0u,
                                                            lazy_mtp_row_lg(k), V));
        }
        const int t_next = out_tokens.back();
        if (static_cast<uint32_t>(n) == n_gpu && t_next == static_cast<int>(a[n])) {
            T.guess = t_next;
        } else {
            const uint32_t first = std::min(static_cast<uint32_t>(n), n_gpu), rows = static_cast<uint32_t>(n) + 1u - first;
            std::vector<int> nx(vt.begin() + first + 1, vt.begin() + n + 1);
            nx.push_back(t_next);
            I.prepare_kv_write(old_pos + static_cast<int>(first), static_cast<int>(rows), /*is_mtp=*/true);
            ms += I.run_mtp_rows(first, rows, nx.data());
            fix_rows = rows;
            T.pend = 2;
            T.guess = t_next;
            T.d1 = draft();
            T.c1 = I.draft_conf();
        }
    }
    if (trace) {
        const auto w2 = std::chrono::steady_clock::now();
        std::fprintf(stderr, "[mtp] pos %d k %d accepted %d | draft wall %.3f gpu %.3f | verify wall %.3f gpu %.3f enc %.3f ms | conf", I.pos, k,
                     n, std::chrono::duration<double, std::milli>(w1 - w0).count(), draft_gpu,
                     std::chrono::duration<double, std::milli>(w2 - w1).count(), ms - draft_gpu, I.enc_ms);
        for (float c : conf) std::fprintf(stderr, " %.4f", c);
        if (sampler != nullptr) std::fprintf(stderr, " | gpu accepted %u, MTP rows run again %u", n_gpu, fix_rows);
        std::fprintf(stderr, "\n");
    }
    for (auto& p : I.ples) p->keep(static_cast<uint32_t>(n + 1));
    T.note(vt.data(), static_cast<size_t>(n) + 1u);
    if (used_pld && n > 0) {
        I.suffix_cursor = sr.b[0].best_pos + n;
        I.suffix_from_sess = sr.b[0].from_session;
        if (n == k) I.suffix_streak = std::min(I.suffix_streak + 1, 4);
        else if (n >= 4) I.suffix_streak = std::max(1, I.suffix_streak);
        else I.suffix_streak = 0;
    } else {
        I.suffix_cursor = -1;
        I.suffix_streak = 0;
    }
    I.push_history(vt.data(), static_cast<size_t>(n) + 1u, /*reset_cursor=*/false);
    T.commit = true;
    T.keep = static_cast<uint32_t>(n + 1);
    T.vM = M;
    I.pos += n + 1;
    I.kv_pool.commit_tokens(I.active_kv_pages, old_pos, vt.data(), n + 1, 0, 0);
    I.kv_pool.truncate_seq(I.active_kv_pages, old_pos + n + 1);
    I.sync_page_table_gpu(false, static_cast<size_t>(old_pos >> RadixKvPool::PAGE_SHIFT));
    I.mtp_pool.commit_tokens(I.mtp_kv_pages, old_pos, vt.data(), n + 1, 0, 0);
    I.mtp_pool.truncate_seq(I.mtp_kv_pages, old_pos + n + 1);
    I.sync_page_table_gpu(true, static_cast<size_t>(old_pos >> RadixKvPool::PAGE_SHIFT));
    if (stats != nullptr) {
        stats->gpu_ms += ms;
        stats->tokens_processed += n + 1;
        stats->mtp_drafted += k;
        stats->mtp_accepted += n;
        if (used_pld) stats->pld_hits += 1;
    }
}

// ------------------------------------------------------------------------------------------------ RAM snapshots, MICACHE3 & keep_warm
namespace {

struct Q4DiskStateMeta {
    uint32_t version;
    uint32_t kv_bits;
    uint32_t bkeys_f16;
    uint32_t n_gdn;
    uint32_t n_attn;
    uint32_t n_ple;
    uint32_t ple_hist_len;
    uint32_t ring_tail_rows;
    uint32_t mtp_on;
    uint32_t mtp_pend;
    int32_t mtp_guess;
    int32_t mtp_d1;
    float mtp_c1;
    uint32_t mtp_pos;
    uint64_t mtp_n_seen;
    uint64_t mtp_n_high;
};
static_assert(sizeof(Q4DiskStateMeta) == 72, "Q4DiskStateMeta size");

}  // namespace

bool Qwen4Model::has_pending_save() const { return impl_->save_in_flight.load(std::memory_order_acquire); }
void Qwen4Model::wait_pending_save() { impl_->wait_pending_save(); }
void Qwen4Model::set_prefill_cancel_check(std::function<bool()> fn) { impl_->prefill_cancel_fn = std::move(fn); }
bool Qwen4Model::was_prefill_cancelled() const { return impl_->prefill_cancelled; }

bool Qwen4Model::save_ram_snapshot(const std::vector<int>& tokens, const std::vector<uint64_t>& image_hashes, int pin_priority) {
    Impl& I = *impl_;
    if (!image_hashes.empty()) return false;
    I.flush_pending_commit();
    I.flush_df_pending_commit();
    if (I.pos <= 0 || static_cast<int>(tokens.size()) != I.pos) return false;

    for (auto& s : I.ram_snapshots) {
        if (!s.valid) continue;
        if (s.save_cb != nil) {
            id<MTLCommandBuffer> scb = (id<MTLCommandBuffer>)s.save_cb;
            if (scb.status >= MTLCommandBufferStatusCompleted) {
                const bool ok = (scb.error == nil && scb.status == MTLCommandBufferStatusCompleted);
                s.save_cb = nil;
                if (!ok) {
                    I.kv_pool.release_pages(s.page_slots);
                    I.mtp_pool.release_pages(s.mtp_page_slots);
                    s.valid = false;
                    continue;
                }
            }
        }
        if (s.position == I.pos && s.tokens == tokens) {
            s.pin_priority = std::max(s.pin_priority, pin_priority);
            s.last_used_seq = ++I.ram_snap_seq;
            return true;
        }
    }

    const size_t cs_bytes = size_t(I.bd.conv_kernel - 1u) * I.bd.C() * sizeof(float);
    const size_t ss_bytes = size_t(I.bd.Hv) * I.bd.Dv * I.bd.Dk * sizeof(float);
    const size_t mtp_h_bytes = I.mtp.on ? (size_t(I.dims.HC) * I.dims.D * sizeof(float)) : 0ull;
    const size_t df_ring_bytes = (I.df.on && !I.df.k_cache.empty()) ? [(id<MTLBuffer>)I.df.k_cache[0] length] : 0ull;
    size_t slot_bytes = I.gdn.size() * (cs_bytes + ss_bytes) + 2ull * mtp_h_bytes +
                        2ull * I.df.k_cache.size() * df_ring_bytes;
    for (const auto& p : I.ples) slot_bytes += p->conv_state_bytes();

    size_t target_idx = I.ram_snapshots.size();
    for (size_t i = 0; i < I.ram_snapshots.size(); ++i) {
        if (!I.ram_snapshots[i].valid) {
            if (target_idx == I.ram_snapshots.size() || I.ram_snapshots[i].last_used_seq < I.ram_snapshots[target_idx].last_used_seq)
                target_idx = i;
        }
    }
    if (target_idx == I.ram_snapshots.size()) {
        if (I.ram_snapshots.size() < Impl::MAX_RAM_SNAPSHOTS) {
            I.ram_snapshots.emplace_back();
            target_idx = I.ram_snapshots.size() - 1u;
        } else {
            target_idx = 0;
            for (size_t i = 1; i < I.ram_snapshots.size(); ++i) {
                const auto& cur = I.ram_snapshots[i];
                const auto& best = I.ram_snapshots[target_idx];
                if (cur.pin_priority < best.pin_priority ||
                    (cur.pin_priority == best.pin_priority && cur.last_used_seq < best.last_used_seq))
                    target_idx = i;
            }
        }
    }

    Impl::RamSnapshot& slot = I.ram_snapshots[target_idx];
    I.service_snapshot_pressure_and_volatility();
    if (slot.save_cb != nil) {
        [(id<MTLCommandBuffer>)slot.save_cb waitUntilCompleted];
        slot.save_cb = nil;
    }
    if (slot_bytes > 0) {
        if (slot.state_buf != nil &&
            ([(id<MTLBuffer>)slot.state_buf length] < slot_bytes ||
             !mi::state_bank::pin_buffer_nonvolatile(slot.state_buf))) {
            mi::state_bank::discard_and_release_buffer(slot.state_buf);
        }
        if (slot.state_buf == nil)
            slot.state_buf = I.ctx.alloc_private(slot_bytes);
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)I.ctx.new_command_buffer();
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            size_t off = 0;
            for (const q4m::GdnState& g : I.gdn) {
                [blit copyFromBuffer:(id<MTLBuffer>)g.conv sourceOffset:0 toBuffer:(id<MTLBuffer>)slot.state_buf destinationOffset:off size:cs_bytes];
                off += cs_bytes;
                [blit copyFromBuffer:(id<MTLBuffer>)g.ssm sourceOffset:0 toBuffer:(id<MTLBuffer>)slot.state_buf destinationOffset:off size:ss_bytes];
                off += ss_bytes;
            }
            for (const auto& p : I.ples) {
                const size_t pb = p->conv_state_bytes();
                [blit copyFromBuffer:(id<MTLBuffer>)p->conv_state_buf() sourceOffset:0 toBuffer:(id<MTLBuffer>)slot.state_buf destinationOffset:off size:pb];
                off += pb;
            }
            if (I.mtp.on && mtp_h_bytes > 0) {
                [blit copyFromBuffer:(id<MTLBuffer>)I.mtp.hlast sourceOffset:0 toBuffer:(id<MTLBuffer>)slot.state_buf destinationOffset:off size:mtp_h_bytes];
                off += mtp_h_bytes;
                [blit copyFromBuffer:(id<MTLBuffer>)I.mtp.hpend sourceOffset:0 toBuffer:(id<MTLBuffer>)slot.state_buf destinationOffset:off size:mtp_h_bytes];
                off += mtp_h_bytes;
            }
            if (I.df.on && df_ring_bytes > 0) {
                for (size_t l = 0; l < I.df.k_cache.size(); ++l) {
                    [blit copyFromBuffer:(id<MTLBuffer>)I.df.k_cache[l] sourceOffset:0 toBuffer:(id<MTLBuffer>)slot.state_buf destinationOffset:off size:df_ring_bytes];
                    off += df_ring_bytes;
                    [blit copyFromBuffer:(id<MTLBuffer>)I.df.v_cache[l] sourceOffset:0 toBuffer:(id<MTLBuffer>)slot.state_buf destinationOffset:off size:df_ring_bytes];
                    off += df_ring_bytes;
                }
            }
            [blit endEncoding];
            slot.save_cb = cb;
            [cb commit];
        }
    }

    I.kv_pool.release_pages(slot.page_slots);
    slot.page_slots = I.active_kv_pages;
    I.kv_pool.retain_pages(slot.page_slots);
    I.mtp_pool.release_pages(slot.mtp_page_slots);
    if (I.mtp.on) {
        slot.mtp_page_slots = I.mtp_kv_pages;
        I.mtp_pool.retain_pages(slot.mtp_page_slots);
    }
    I.copy_ring_tails_out(static_cast<uint32_t>(I.pos), slot.qsa_ring_tails);
    slot.ple_hist.resize(I.ples.size());
    slot.ple_valid.resize(I.ples.size());
    for (size_t j = 0; j < I.ples.size(); ++j) {
        bool v = false;
        I.ples[j]->get_host_state(slot.ple_hist[j], v);
        slot.ple_valid[j] = v ? 1u : 0u;
    }
    slot.tokens = tokens;
    slot.position = I.pos;
    slot.mtp_on = I.mtp.on;
    slot.mtp_pend = I.mtp.pend;
    slot.mtp_guess = I.mtp.guess;
    slot.mtp_d1 = I.mtp.d1;
    slot.mtp_c1 = I.mtp.c1;
    slot.mtp_n_seen = I.mtp.n_seen;
    slot.mtp_n_high = I.mtp.n_high;
    slot.df_on = I.df.on;
    slot.df_kv_len = I.df.kv_len;
    slot.df_ring_valid_from = I.df.ring_valid_from;
    slot.df_n_seen = I.df.n_seen;
    slot.df_n_high = I.df.n_high;
    slot.pin_priority = pin_priority;
    slot.last_used_seq = ++I.ram_snap_seq;
    slot.valid = true;
    return true;
}

int Qwen4Model::restore_best_ram_snapshot(const std::vector<int>& target_tokens, std::vector<int>& out_tokens,
                                          const std::vector<uint64_t>& target_image_hashes,
                                          std::vector<uint64_t>* out_image_hashes) {
    Impl& I = *impl_;
    if (out_image_hashes) out_image_hashes->clear();
    if (!target_image_hashes.empty() || target_tokens.size() <= 1u || I.ram_snapshots.empty()) return 0;
    I.service_snapshot_pressure_and_volatility();

    int best_idx = -1;
    for (size_t i = 0; i < I.ram_snapshots.size(); ++i) {
        auto& s = I.ram_snapshots[i];
        if (!s.valid) continue;
        if (s.save_cb != nil) {
            id<MTLCommandBuffer> scb = (id<MTLCommandBuffer>)s.save_cb;
            if (scb.status >= MTLCommandBufferStatusCompleted) {
                const bool ok = (scb.error == nil && scb.status == MTLCommandBufferStatusCompleted);
                s.save_cb = nil;
                if (!ok) {
                    I.kv_pool.release_pages(s.page_slots);
                    I.mtp_pool.release_pages(s.mtp_page_slots);
                    s.valid = false;
                    continue;
                }
            }
        }
        if (s.position <= 0 || s.position >= static_cast<int>(target_tokens.size())) continue;
        if (s.tokens.size() != static_cast<size_t>(s.position)) continue;
        const size_t need_pages = (static_cast<size_t>(s.position) + RadixKvPool::PAGE_TOK - 1u) >> RadixKvPool::PAGE_SHIFT;
        if (!I.kv.empty() && s.page_slots.size() < need_pages) continue;
        if (!std::equal(s.tokens.begin(), s.tokens.end(), target_tokens.begin())) continue;
        if (best_idx < 0 || s.position > I.ram_snapshots[static_cast<size_t>(best_idx)].position ||
            (s.position == I.ram_snapshots[static_cast<size_t>(best_idx)].position &&
             s.last_used_seq > I.ram_snapshots[static_cast<size_t>(best_idx)].last_used_seq))
            best_idx = static_cast<int>(i);
    }
    if (best_idx < 0) return 0;

    Impl::RamSnapshot& best = I.ram_snapshots[static_cast<size_t>(best_idx)];
    if (best.save_cb != nil) {
        id<MTLCommandBuffer> scb = (id<MTLCommandBuffer>)best.save_cb;
        [scb waitUntilCompleted];
        const bool ok = (scb.error == nil && scb.status == MTLCommandBufferStatusCompleted);
        best.save_cb = nil;
        if (!ok) {
            I.kv_pool.release_pages(best.page_slots);
            I.mtp_pool.release_pages(best.mtp_page_slots);
            best.valid = false;
            return 0;
        }
    }
    I.wait_mtp_step();
    I.mtp.commit = false;

    const size_t cs_bytes = size_t(I.bd.conv_kernel - 1u) * I.bd.C() * sizeof(float);
    const size_t ss_bytes = size_t(I.bd.Hv) * I.bd.Dv * I.bd.Dk * sizeof(float);
    const size_t mtp_h_bytes = I.mtp.on ? (size_t(I.dims.HC) * I.dims.D * sizeof(float)) : 0ull;
    const size_t df_ring_bytes = (I.df.on && best.df_on && !I.df.k_cache.empty()) ? [(id<MTLBuffer>)I.df.k_cache[0] length] : 0ull;
    if (best.state_buf != nil) {
        if (!mi::state_bank::pin_buffer_nonvolatile(best.state_buf)) {
            mi::state_bank::discard_and_release_buffer(best.state_buf);
            I.kv_pool.release_pages(best.page_slots);
            I.mtp_pool.release_pages(best.mtp_page_slots);
            best.valid = false;
            return 0;
        }
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)I.ctx.new_command_buffer();
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            size_t off = 0;
            for (const q4m::GdnState& g : I.gdn) {
                [blit copyFromBuffer:(id<MTLBuffer>)best.state_buf sourceOffset:off toBuffer:(id<MTLBuffer>)g.conv destinationOffset:0 size:cs_bytes];
                off += cs_bytes;
                [blit copyFromBuffer:(id<MTLBuffer>)best.state_buf sourceOffset:off toBuffer:(id<MTLBuffer>)g.ssm destinationOffset:0 size:ss_bytes];
                off += ss_bytes;
            }
            for (auto& p : I.ples) {
                const size_t pb = p->conv_state_bytes();
                [blit copyFromBuffer:(id<MTLBuffer>)best.state_buf sourceOffset:off toBuffer:(id<MTLBuffer>)p->conv_state_buf() destinationOffset:0 size:pb];
                off += pb;
            }
            if (I.mtp.on && best.mtp_on && mtp_h_bytes > 0) {
                [blit copyFromBuffer:(id<MTLBuffer>)best.state_buf sourceOffset:off toBuffer:(id<MTLBuffer>)I.mtp.hlast destinationOffset:0 size:mtp_h_bytes];
                off += mtp_h_bytes;
                [blit copyFromBuffer:(id<MTLBuffer>)best.state_buf sourceOffset:off toBuffer:(id<MTLBuffer>)I.mtp.hpend destinationOffset:0 size:mtp_h_bytes];
                off += mtp_h_bytes;
            }
            if (df_ring_bytes > 0) {
                for (size_t l = 0; l < I.df.k_cache.size(); ++l) {
                    [blit copyFromBuffer:(id<MTLBuffer>)best.state_buf sourceOffset:off toBuffer:(id<MTLBuffer>)I.df.k_cache[l] destinationOffset:0 size:df_ring_bytes];
                    off += df_ring_bytes;
                    [blit copyFromBuffer:(id<MTLBuffer>)best.state_buf sourceOffset:off toBuffer:(id<MTLBuffer>)I.df.v_cache[l] destinationOffset:0 size:df_ring_bytes];
                    off += df_ring_bytes;
                }
            }
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error || cb.status != MTLCommandBufferStatusCompleted) {
                reset();
                return 0;
            }
        }
        mi::state_bank::mark_buffer_volatile(best.state_buf);
    }

    for (size_t j = 0; j < I.ples.size(); ++j)
        I.ples[j]->set_host_state(best.ple_hist[j], best.ple_valid[j] != 0u);
    I.copy_ring_tails_in(static_cast<uint32_t>(best.position), best.qsa_ring_tails.empty() ? nullptr : best.qsa_ring_tails.data());

    std::vector<uint32_t> new_main = best.page_slots;
    I.kv_pool.retain_pages(new_main);
    I.kv_pool.release_pages(I.active_kv_pages);
    I.active_kv_pages = std::move(new_main);
    I.sync_page_table_gpu(false);
    if (I.mtp.on) {
        std::vector<uint32_t> new_mtp = best.mtp_page_slots;
        I.mtp_pool.retain_pages(new_mtp);
        I.mtp_pool.release_pages(I.mtp_kv_pages);
        I.mtp_kv_pages = std::move(new_mtp);
        I.sync_page_table_gpu(true);
        I.mtp.pend = best.mtp_pend;
        I.mtp.guess = best.mtp_guess;
        I.mtp.d1 = best.mtp_d1;
        I.mtp.c1 = best.mtp_c1;
        I.mtp.n_seen = best.mtp_n_seen;
        I.mtp.n_high = best.mtp_n_high;
    }

    I.pos = best.position;
    if (I.df.on) {
        I.df.pending_commit = 0;
        if (best.df_on) {
            I.df.kv_len = best.df_kv_len;
            I.df.ring_valid_from = best.df_ring_valid_from;
            I.df.n_seen = best.df_n_seen;
            I.df.n_high = best.df_n_high;
        } else {
            I.df.kv_len = best.position;
            I.df.ring_valid_from = best.position;
            I.df.n_seen = I.df.n_high = 0;
            I.df.note(best.tokens.data(), best.tokens.size());
        }
    }
    I.token_history = best.tokens;
    I.rebuild_suffix_from_history();
    best.last_used_seq = ++I.ram_snap_seq;
    out_tokens = best.tokens;
    return best.position;
}

void Qwen4Model::clear_ram_snapshots() {
    Impl& I = *impl_;
    for (auto& s : I.ram_snapshots) {
        if (s.save_cb != nil) {
            [(id<MTLCommandBuffer>)s.save_cb waitUntilCompleted];
            s.save_cb = nil;
        }
        I.kv_pool.release_pages(s.page_slots);
        I.mtp_pool.release_pages(s.mtp_page_slots);
    }
    I.ram_snapshots.clear();
    if (I.kv_pool.total_token_capacity() > 8192u) I.trim_empty_kv_slabs(1u, /*is_mtp=*/false);
    if (I.mtp.on && I.mtp_pool.total_token_capacity() > 8192u) I.trim_empty_kv_slabs(1u, /*is_mtp=*/true);
}

void Qwen4Model::keep_warm() {
    Impl& I = *impl_;
    if (!I.ctx.supports_residency_set()) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)I.ctx.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            std::vector<__unsafe_unretained id<MTLResource>> res;
            res.reserve(I.res_allocs.size() + I.resident_slab_bufs.size());
            for (id b : I.res_allocs) if (b != nil) res.push_back((id<MTLBuffer>)b);
            for (id b : I.resident_slab_bufs) if (b != nil) res.push_back((id<MTLBuffer>)b);
            if (!res.empty()) [enc useResources:res.data() count:res.size() usage:MTLResourceUsageRead];
            I.br.encode_copy_f32(enc, I.e, 0, I.y, 0, 1u);
            [enc endEncoding];
            [cb commit];
        }
    }
    const auto now = std::chrono::steady_clock::now();
    if (I.ane && (!I.has_ane_warm || std::chrono::duration<double>(now - I.last_ane_warm).count() >= 10.0)) {
        I.ane->ping();
        I.last_ane_warm = now;
        I.has_ane_warm = true;
    }
}

bool Qwen4Model::save_state_to_file(const std::string& path, const std::vector<int>& tokens,
                                    const std::vector<uint64_t>& image_hashes) {
    Impl& I = *impl_;
    if (!image_hashes.empty()) return false;
    I.flush_pending_commit();
    I.flush_df_pending_commit();
    if (I.pos <= 0 || static_cast<int>(tokens.size()) != I.pos) return false;
    I.wait_pending_save();

    const uint32_t u_pos = static_cast<uint32_t>(I.pos);
    const uint32_t mtp_pos = I.mtp.on ? ((I.mtp.pend == 2) ? u_pos : (u_pos > 0 ? u_pos - 1u : 0u)) : 0u;
    const uint32_t cr = I.bd.qsa_dims.compress, id_dim = I.bd.qsa_dims.ID;
    const uint32_t ring_tail_rows = I.bd.qsa ? std::min(u_pos, cr) : 0u;
    std::vector<std::vector<int64_t>> ple_hists(I.ples.size());
    std::vector<uint8_t> ple_valids(I.ples.size());
    uint32_t ple_hist_len = 0u;
    for (size_t j = 0; j < I.ples.size(); ++j) {
        bool v = false;
        I.ples[j]->get_host_state(ple_hists[j], v);
        ple_valids[j] = v ? 1u : 0u;
        ple_hist_len = static_cast<uint32_t>(ple_hists[j].size());
    }

    auto align16 = [](size_t v) -> size_t { return (v + 15ull) & ~15ull; };
    const size_t meta_sz = align16(sizeof(Q4DiskStateMeta));
    const size_t ple_meta_entry = align16(8ull + size_t(ple_hist_len) * sizeof(int64_t));
    const size_t ple_meta_sz = I.ples.size() * ple_meta_entry;
    std::vector<float> ring_tails;
    I.copy_ring_tails_out(u_pos, ring_tails);
    const size_t ring_sz = align16(ring_tails.size() * sizeof(float));

    const size_t cs_bytes = size_t(I.bd.conv_kernel - 1u) * I.bd.C() * sizeof(float);
    const size_t ss_bytes = size_t(I.bd.Hv) * I.bd.Dv * I.bd.Dk * sizeof(float);
    const size_t elem_div = (I.bd.kv_bits == 16u) ? 1ull : ((I.bd.kv_bits == 8u) ? 2ull : 4ull);
    const size_t kv_active = (static_cast<size_t>(u_pos) * I.bd.Hkv * I.bd.Dh * sizeof(uint16_t)) / elem_div;
    const size_t sb_active = (I.bd.kv_bits < 16u)
        ? (static_cast<size_t>(u_pos) * I.bd.Hkv * (I.bd.Dh / 64u) * 2u * sizeof(uint16_t))
        : 0ull;
    const size_t bk_active = I.bd.qsa ? (static_cast<size_t>(u_pos / cr) * id_dim * (I.bd.bkeys_f16 ? 2ull : 4ull)) : 0ull;

    const size_t mtp_h_bytes = I.mtp.on ? (size_t(I.dims.HC) * I.dims.D * sizeof(float)) : 0ull;
    const size_t mtp_kv_active = I.mtp.on ? ((static_cast<size_t>(mtp_pos) * I.bd.Hkv * I.bd.Dh * sizeof(uint16_t)) / elem_div) : 0ull;
    const size_t mtp_sb_active = (I.mtp.on && I.bd.kv_bits < 16u)
        ? (static_cast<size_t>(mtp_pos) * I.bd.Hkv * (I.bd.Dh / 64u) * 2u * sizeof(uint16_t))
        : 0ull;
    const size_t mtp_bk_active = (I.mtp.on && I.bd.qsa && I.mtp_has_qsa)
        ? (static_cast<size_t>(mtp_pos / cr) * id_dim * (I.bd.bkeys_f16 ? 2ull : 4ull))
        : 0ull;

    size_t total_state = meta_sz + ple_meta_sz + ring_sz + I.gdn.size() * (cs_bytes + ss_bytes);
    for (const auto& p : I.ples) total_state += align16(p->conv_state_bytes());
    total_state += I.kv.size() * (2ull * kv_active + 2ull * sb_active + bk_active);
    if (I.mtp.on) total_state += 2ull * mtp_h_bytes + 2ull * mtp_kv_active + 2ull * mtp_sb_active + mtp_bk_active;

    const auto mem_budgets = MemoryGovernor::compute_budgets(I.ctx.recommended_max_working_set_size());
    size_t staging_cap = mem_budgets.micache_staging_bytes;
    if (const char* ov = std::getenv("MOMETAL_MICACHE_STREAM_THRESHOLD_BYTES")) {
        const unsigned long long v = std::strtoull(ov, nullptr, 10);
        if (v >= 65536ull) staging_cap = static_cast<size_t>(v);
    }

    if (total_state > staging_cap) {
        // Bounded <=64 MiB (16 MiB <=24 GiB) F_NOCACHE streaming MICACHE3 save — 100% wire-compatible,
        // cuts 1M Qwen4 checkpoint staging RAM from 12.7 GiB to <=64 MiB.
        PrefixCacheHeader hdr{};
        std::memcpy(hdr.magic, "MICACHE3", 8);
        hdr.model_hash = compute_model_hash(I.info);
        hdr.pos = u_pos;
        hdr.reserved = MICACHE_FLAG_ALIGNED16 | (I.mtp.on ? (0x80000000u | (mtp_pos & 0x0FFFFFFFu)) : 0u);
        hdr.state_bytes = total_state;
        MultimodalCacheMeta meta{0, 0u};
        MicacheV3Ext v3_ext{};
        v3_ext.flags = MICACHE_V3_FLAG_HAS_CHECKSUM;

        const size_t tok_bytes = tokens.size() * sizeof(int);
        const uint64_t v3_ext_off = sizeof(hdr) + tok_bytes + sizeof(meta);
        const uint64_t pre_pad_off = v3_ext_off + sizeof(v3_ext);
        const uint64_t state_base_off = micache_align16(pre_pad_off);
        const size_t pad_bytes = static_cast<size_t>(state_base_off - pre_pad_off);

        const uint64_t tmp_seq = I.save_tmp_seq.fetch_add(1ull, std::memory_order_relaxed);
        const std::string tmp_path = path + "." + std::to_string(static_cast<long>(::getpid())) + "." +
                                     std::to_string(tmp_seq) + ".tmp";
        int fd = ::open(tmp_path.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
        if (fd < 0) return false;
        set_fd_nocache(fd);

        auto pwrite_all = [&](const void* buf, size_t nbytes, uint64_t file_off) -> bool {
            const uint8_t* p = static_cast<const uint8_t*>(buf);
            size_t done = 0;
            while (done < nbytes) {
                const size_t chunk = std::min<size_t>(nbytes - done, 16ull << 20);
                ssize_t w = ::pwrite(fd, p + done, chunk, static_cast<off_t>(file_off + done));
                if (w < 0) {
                    if (errno == EINTR) continue;
                    return false;
                }
                if (w == 0) return false;
                done += static_cast<size_t>(w);
            }
            return true;
        };
        auto cleanup_fail = [&]() -> bool {
            ::close(fd);
            std::error_code ec;
            std::filesystem::remove(tmp_path, ec);
            return false;
        };

        std::vector<uint8_t> host_prefix(meta_sz + ple_meta_sz + ring_sz, 0u);
        Q4DiskStateMeta dm{};
        dm.version = 1u;
        dm.kv_bits = I.bd.kv_bits;
        dm.bkeys_f16 = I.bd.bkeys_f16 ? 1u : 0u;
        dm.n_gdn = static_cast<uint32_t>(I.gdn.size());
        dm.n_attn = static_cast<uint32_t>(I.kv.size());
        dm.n_ple = static_cast<uint32_t>(I.ples.size());
        dm.ple_hist_len = ple_hist_len;
        dm.ring_tail_rows = ring_tail_rows;
        dm.mtp_on = I.mtp.on ? 1u : 0u;
        dm.mtp_pend = static_cast<uint32_t>(I.mtp.pend);
        dm.mtp_guess = I.mtp.guess;
        dm.mtp_d1 = I.mtp.d1;
        dm.mtp_c1 = I.mtp.c1;
        dm.mtp_pos = mtp_pos;
        dm.mtp_n_seen = I.mtp.n_seen;
        dm.mtp_n_high = I.mtp.n_high;
        std::memcpy(host_prefix.data(), &dm, sizeof(dm));
        size_t hoff = meta_sz;
        for (size_t j = 0; j < I.ples.size(); ++j) {
            uint32_t v32 = ple_valids[j];
            std::memcpy(host_prefix.data() + hoff, &v32, 4);
            if (!ple_hists[j].empty()) {
                std::memcpy(host_prefix.data() + hoff + 8, ple_hists[j].data(), ple_hists[j].size() * sizeof(int64_t));
            }
            hoff += ple_meta_entry;
        }
        if (!ring_tails.empty()) {
            std::memcpy(host_prefix.data() + hoff, ring_tails.data(), ring_tails.size() * sizeof(float));
        }

        static constexpr char kZeroPad[16] = {};
        bool ok = pwrite_all(&hdr, sizeof(hdr), 0) &&
                  pwrite_all(tokens.data(), tok_bytes, sizeof(hdr)) &&
                  pwrite_all(&meta, sizeof(meta), sizeof(hdr) + tok_bytes) &&
                  pwrite_all(&v3_ext, sizeof(v3_ext), v3_ext_off) &&
                  (pad_bytes == 0 || pwrite_all(kZeroPad, pad_bytes, pre_pad_off)) &&
                  pwrite_all(host_prefix.data(), host_prefix.size(), state_base_off);
        if (!ok) return cleanup_fail();

        const size_t per_tok_kv = (static_cast<size_t>(I.bd.Hkv) * I.bd.Dh * sizeof(uint16_t)) / elem_div;
        const size_t per_tok_sb = (I.bd.kv_bits < 16u)
            ? (static_cast<size_t>(I.bd.Hkv) * (I.bd.Dh / 64u) * 2u * sizeof(uint16_t))
            : 0ull;
        const size_t bk_row_bytes = I.bd.qsa ? (static_cast<size_t>(id_dim) * (I.bd.bkeys_f16 ? 2ull : 4ull)) : 0ull;
        const size_t per_tok_all = 2u * per_tok_kv + 2u * per_tok_sb + (bk_row_bytes / std::max<uint32_t>(cr, 1u) + 1u);
        size_t max_ple_conv = 0;
        for (const auto& p : I.ples) max_ple_conv = std::max(max_ple_conv, align16(p->conv_state_bytes()));
        const size_t stage_sz = std::min<size_t>(
            std::max<size_t>({staging_cap, cs_bytes + ss_bytes, max_ple_conv, mtp_h_bytes, per_tok_all * 32u + 64u}),
            total_state);

        @autoreleasepool {
            id<MTLBuffer> stage = I.ctx.alloc_shared_uninit(stage_sz);
            const uint8_t* sp = static_cast<const uint8_t*>([stage contents]);

            auto blit_buf_stream = [&](id src_buf, size_t nbytes, size_t pad_to, uint64_t dst_file_off) -> bool {
                size_t done = 0;
                while (done < nbytes) {
                    const size_t chunk = std::min<size_t>(nbytes - done, stage_sz);
                    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)I.ctx.new_command_buffer();
                    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                    [blit copyFromBuffer:(id<MTLBuffer>)src_buf sourceOffset:done toBuffer:stage destinationOffset:0 size:chunk];
                    [blit endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.error || cb.status != MTLCommandBufferStatusCompleted) return false;
                    if (!pwrite_all(sp, chunk, dst_file_off + done)) return false;
                    done += chunk;
                }
                if (pad_to > nbytes) {
                    const size_t zp = pad_to - nbytes;
                    if (!pwrite_all(kZeroPad, zp, dst_file_off + nbytes)) return false;
                }
                return true;
            };

            auto stream_kv_cache = [&](const q4m::KvCache& c, const RadixKvPool& pool, id pt_buf,
                                       uint32_t n_toks, size_t layer_kv_act, size_t layer_sb_act,
                                       bool has_bkeys, uint64_t layer_base_off) -> bool {
                const uint64_t k_base = layer_base_off;
                const uint64_t v_base = k_base + layer_kv_act;
                const uint64_t ks_base = v_base + layer_kv_act;
                const uint64_t vs_base = ks_base + layer_sb_act;
                const uint64_t bk_base = vs_base + layer_sb_act;
                const uint32_t max_slice = std::max<uint32_t>(
                    32u, static_cast<uint32_t>((stage_sz / std::max<size_t>(per_tok_all, 1u)) & ~31ull));
                uint32_t t0 = 0;
                while (t0 < n_toks) {
                    const uint32_t nt = std::min<uint32_t>(max_slice, n_toks - t0);
                    const size_t k_sl = static_cast<size_t>(nt) * per_tok_kv;
                    const size_t sb_sl = static_cast<size_t>(nt) * per_tok_sb;
                    const size_t bk_sl = has_bkeys ? (static_cast<size_t>(nt / cr) * bk_row_bytes) : 0ull;
                    const size_t sk_off = 0;
                    const size_t sv_off = k_sl;
                    const size_t sks_off = 2u * k_sl;
                    const size_t svs_off = 2u * k_sl + sb_sl;
                    const size_t sbk_off = 2u * k_sl + 2u * sb_sl;

                    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)I.ctx.new_command_buffer();
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    I.use_kv_slab_resources(enc, c, pool.num_slabs(), false);
                    I.br.encode_kv_paged_transfer(enc, c, pt_buf, stage, sk_off, sv_off, sks_off, svs_off, sbk_off,
                                                  t0, nt, /*load=*/false, has_bkeys);
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.error || cb.status != MTLCommandBufferStatusCompleted) return false;

                    if (!pwrite_all(sp + sk_off, k_sl, k_base + static_cast<size_t>(t0) * per_tok_kv) ||
                        !pwrite_all(sp + sv_off, k_sl, v_base + static_cast<size_t>(t0) * per_tok_kv) ||
                        (sb_sl > 0 && !pwrite_all(sp + sks_off, sb_sl, ks_base + static_cast<size_t>(t0) * per_tok_sb)) ||
                        (sb_sl > 0 && !pwrite_all(sp + svs_off, sb_sl, vs_base + static_cast<size_t>(t0) * per_tok_sb)) ||
                        (bk_sl > 0 && !pwrite_all(sp + sbk_off, bk_sl, bk_base + static_cast<size_t>(t0 / cr) * bk_row_bytes))) {
                        return false;
                    }
                    t0 += nt;
                }
                return true;
            };

            size_t off = host_prefix.size();
            for (const q4m::GdnState& g : I.gdn) {
                if (!blit_buf_stream(g.conv, cs_bytes, cs_bytes, state_base_off + off)) { ok = false; break; }
                off += cs_bytes;
                if (!blit_buf_stream(g.ssm, ss_bytes, ss_bytes, state_base_off + off)) { ok = false; break; }
                off += ss_bytes;
            }
            for (const auto& p : I.ples) {
                if (!ok) break;
                const size_t pb = p->conv_state_bytes();
                const size_t pb_al = align16(pb);
                ok = blit_buf_stream(p->conv_state_buf(), pb, pb_al, state_base_off + off);
                off += pb_al;
            }
            for (const q4m::KvCache& c : I.kv) {
                if (!ok) break;
                ok = stream_kv_cache(c, I.kv_pool, I.buf_kv_pt, u_pos, kv_active, sb_active, I.bd.qsa, state_base_off + off);
                off += 2ull * kv_active + 2ull * sb_active + bk_active;
            }
            if (ok && I.mtp.on) {
                ok = blit_buf_stream(I.mtp.hlast, mtp_h_bytes, mtp_h_bytes, state_base_off + off);
                off += mtp_h_bytes;
                if (ok) ok = blit_buf_stream(I.mtp.hpend, mtp_h_bytes, mtp_h_bytes, state_base_off + off);
                off += mtp_h_bytes;
                if (ok && mtp_pos > 0u) {
                    ok = stream_kv_cache(I.mtp.kv, I.mtp_pool, I.buf_mtp_pt, mtp_pos, mtp_kv_active, mtp_sb_active,
                                         I.bd.qsa && I.mtp_has_qsa, state_base_off + off);
                }
            }
        }
        if (!ok) return cleanup_fail();

        const uint64_t seed = compute_micache_v3_header_seed(hdr, v3_ext, tokens.data(), tok_bytes, meta, nullptr, 0);
        MicacheFastHasher hasher(seed);
        std::vector<uint8_t> rbuf(std::min<size_t>(4ull << 20, total_state));
        size_t hashed = 0;
        while (hashed < total_state) {
            const size_t want = std::min<size_t>(rbuf.size(), total_state - hashed);
            ssize_t nr = ::pread(fd, rbuf.data(), want, static_cast<off_t>(state_base_off + hashed));
            if (nr < 0) {
                if (errno == EINTR) continue;
                return cleanup_fail();
            }
            if (nr == 0) return cleanup_fail();
            hasher.update(rbuf.data(), static_cast<size_t>(nr));
            hashed += static_cast<size_t>(nr);
        }
        v3_ext.payload_hash = hasher.finalize();
        if (!pwrite_all(&v3_ext, sizeof(v3_ext), v3_ext_off)) return cleanup_fail();
        if (::fsync(fd) != 0) return cleanup_fail();
        if (::close(fd) != 0) {
            std::error_code ec;
            std::filesystem::remove(tmp_path, ec);
            return false;
        }
        std::error_code ec;
        std::filesystem::rename(tmp_path, path, ec);
        if (ec) {
            std::error_code rec;
            std::filesystem::remove(tmp_path, rec);
            return false;
        }
        return true;
    }

    @autoreleasepool {
        id<MTLBuffer> stage = I.ctx.alloc_shared_uninit(total_state);
        uint8_t* sp = static_cast<uint8_t*>([stage contents]);
        std::memset(sp, 0, meta_sz + ple_meta_sz + ring_sz);
        Q4DiskStateMeta dm{};
        dm.version = 1u;
        dm.kv_bits = I.bd.kv_bits;
        dm.bkeys_f16 = I.bd.bkeys_f16 ? 1u : 0u;
        dm.n_gdn = static_cast<uint32_t>(I.gdn.size());
        dm.n_attn = static_cast<uint32_t>(I.kv.size());
        dm.n_ple = static_cast<uint32_t>(I.ples.size());
        dm.ple_hist_len = ple_hist_len;
        dm.ring_tail_rows = ring_tail_rows;
        dm.mtp_on = I.mtp.on ? 1u : 0u;
        dm.mtp_pend = static_cast<uint32_t>(I.mtp.pend);
        dm.mtp_guess = I.mtp.guess;
        dm.mtp_d1 = I.mtp.d1;
        dm.mtp_c1 = I.mtp.c1;
        dm.mtp_pos = mtp_pos;
        dm.mtp_n_seen = I.mtp.n_seen;
        dm.mtp_n_high = I.mtp.n_high;
        std::memcpy(sp, &dm, sizeof(dm));
        size_t off = meta_sz;
        for (size_t j = 0; j < I.ples.size(); ++j) {
            uint32_t v32 = ple_valids[j];
            std::memcpy(sp + off, &v32, 4);
            if (!ple_hists[j].empty()) std::memcpy(sp + off + 8, ple_hists[j].data(), ple_hists[j].size() * sizeof(int64_t));
            off += ple_meta_entry;
        }
        if (!ring_tails.empty()) std::memcpy(sp + off, ring_tails.data(), ring_tails.size() * sizeof(float));
        off += ring_sz;
        const size_t gpu_start = off;

        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)I.ctx.new_command_buffer();
        // Step 1: blit GDN states, PLE conv states, and MTP hlast/hpend.
        {
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            size_t boff = gpu_start;
            for (const q4m::GdnState& g : I.gdn) {
                [blit copyFromBuffer:(id<MTLBuffer>)g.conv sourceOffset:0 toBuffer:stage destinationOffset:boff size:cs_bytes];
                boff += cs_bytes;
                [blit copyFromBuffer:(id<MTLBuffer>)g.ssm sourceOffset:0 toBuffer:stage destinationOffset:boff size:ss_bytes];
                boff += ss_bytes;
            }
            for (const auto& p : I.ples) {
                const size_t pb = p->conv_state_bytes();
                [blit copyFromBuffer:(id<MTLBuffer>)p->conv_state_buf() sourceOffset:0 toBuffer:stage destinationOffset:boff size:pb];
                boff += align16(pb);
            }
            boff += I.kv.size() * (2ull * kv_active + 2ull * sb_active + bk_active);
            if (I.mtp.on) {
                [blit copyFromBuffer:(id<MTLBuffer>)I.mtp.hlast sourceOffset:0 toBuffer:stage destinationOffset:boff size:mtp_h_bytes];
                boff += mtp_h_bytes;
                [blit copyFromBuffer:(id<MTLBuffer>)I.mtp.hpend sourceOffset:0 toBuffer:stage destinationOffset:boff size:mtp_h_bytes];
                boff += mtp_h_bytes;
            }
            [blit endEncoding];
        }
        // Step 2: pack paged KV + QSA block keys into the contiguous MICACHE3 layout.
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            size_t koff = gpu_start + I.gdn.size() * (cs_bytes + ss_bytes);
            for (const auto& p : I.ples) koff += align16(p->conv_state_bytes());
            for (const q4m::KvCache& c : I.kv) {
                I.use_kv_slab_resources(enc, c, I.kv_pool.num_slabs(), false);
                I.br.encode_kv_paged_transfer(enc, c, I.buf_kv_pt, stage, koff, koff + kv_active, koff + 2ull * kv_active,
                                              koff + 2ull * kv_active + sb_active, koff + 2ull * kv_active + 2ull * sb_active,
                                              0u, u_pos, /*load=*/false, I.bd.qsa);
                koff += 2ull * kv_active + 2ull * sb_active + bk_active;
            }
            if (I.mtp.on && mtp_pos > 0u) {
                koff += 2ull * mtp_h_bytes;
                I.use_kv_slab_resources(enc, I.mtp.kv, I.mtp_pool.num_slabs(), false);
                I.br.encode_kv_paged_transfer(enc, I.mtp.kv, I.buf_mtp_pt, stage, koff, koff + mtp_kv_active,
                                              koff + 2ull * mtp_kv_active, koff + 2ull * mtp_kv_active + mtp_sb_active,
                                              koff + 2ull * mtp_kv_active + 2ull * mtp_sb_active,
                                              0u, mtp_pos, /*load=*/false, I.bd.qsa && I.mtp_has_qsa);
            }
            [enc endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error || cb.status != MTLCommandBufferStatusCompleted) return false;

        PrefixCacheHeader hdr{};
        std::memcpy(hdr.magic, "MICACHE3", 8);
        hdr.model_hash = compute_model_hash(I.info);
        hdr.pos = u_pos;
        hdr.reserved = MICACHE_FLAG_ALIGNED16 | (I.mtp.on ? (0x80000000u | (mtp_pos & 0x0FFFFFFFu)) : 0u);
        hdr.state_bytes = total_state;
        MultimodalCacheMeta meta{0, 0u};
        MicacheV3Ext v3_ext{};
        v3_ext.flags = MICACHE_V3_FLAG_HAS_CHECKSUM;

        std::shared_ptr<void> stage_owner((void*)CFBridgingRetain(stage), [](void* p) {
            if (p) CFRelease(p);
        });
        const void* stage_ptr = [stage contents];
        std::vector<int> toks_copy = tokens;
        std::string path_copy = path;
        const uint64_t tmp_seq = I.save_tmp_seq.fetch_add(1ull, std::memory_order_relaxed);
        const uint64_t pre_pad_off = sizeof(hdr) + static_cast<uint64_t>(toks_copy.size()) * sizeof(int) + sizeof(meta) + sizeof(v3_ext);
        const size_t pad_bytes = static_cast<size_t>(micache_align16(pre_pad_off) - pre_pad_off);

        try {
            I.save_in_flight.store(true, std::memory_order_release);
            I.save_thread = std::thread([&I, stage_owner = std::move(stage_owner), stage_ptr, hdr, meta, v3_ext, pad_bytes, tmp_seq,
                                         toks_copy = std::move(toks_copy), path_copy = std::move(path_copy), total_state]() mutable {
                struct SaveFlagGuard {
                    std::atomic<bool>& flag;
                    ~SaveFlagGuard() { flag.store(false, std::memory_order_release); }
                } flag_guard{I.save_in_flight};

                v3_ext.payload_hash = compute_micache_v3_hash(hdr, v3_ext, toks_copy.data(), toks_copy.size() * sizeof(int),
                                                              meta, nullptr, 0, stage_ptr, total_state);
                const std::string tmp_path = path_copy + "." + std::to_string(static_cast<long>(::getpid())) + "." +
                                             std::to_string(tmp_seq) + ".tmp";
                int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
                if (fd < 0) return;
                set_fd_nocache(fd);
                auto write_all = [&](const void* buf, size_t nbytes) -> bool {
                    const uint8_t* p = static_cast<const uint8_t*>(buf);
                    size_t done = 0;
                    while (done < nbytes) {
                        const size_t chunk = std::min<size_t>(nbytes - done, 16ull * 1024ull * 1024ull);
                        ssize_t w = ::write(fd, p + done, chunk);
                        if (w < 0) {
                            if (errno == EINTR) continue;
                            return false;
                        }
                        if (w == 0) return false;
                        done += static_cast<size_t>(w);
                    }
                    return true;
                };
                static constexpr char kZeroPad[16] = {};
                bool ok = write_all(&hdr, sizeof(hdr)) &&
                          write_all(toks_copy.data(), toks_copy.size() * sizeof(int)) &&
                          write_all(&meta, sizeof(meta)) &&
                          write_all(&v3_ext, sizeof(v3_ext)) &&
                          (pad_bytes == 0 || write_all(kZeroPad, pad_bytes)) &&
                          write_all(stage_ptr, total_state);
                if (ok && ::fsync(fd) != 0) ok = false;
                if (::close(fd) != 0) ok = false;
                if (ok) {
                    std::error_code ec;
                    std::filesystem::rename(tmp_path, path_copy, ec);
                    if (ec) {
                        std::error_code rec;
                        std::filesystem::remove(tmp_path, rec);
                    }
                } else {
                    std::error_code ec;
                    std::filesystem::remove(tmp_path, ec);
                }
            });
            return true;
        } catch (...) {
            I.save_in_flight.store(false, std::memory_order_release);
            return false;
        }
    }
}

bool Qwen4Model::load_state_from_file(const std::string& path, std::vector<int>& out_tokens,
                                      std::vector<uint64_t>& out_image_hashes) {
    Impl& I = *impl_;
    out_image_hashes.clear();
    I.wait_pending_save();

    int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < static_cast<off_t>(sizeof(PrefixCacheHeader))) {
        ::close(fd);
        return false;
    }
    const size_t file_size = static_cast<size_t>(st.st_size);
    const size_t page_sz = static_cast<size_t>(::getpagesize());
    const size_t map_len = ((file_size + page_sz - 1u) / page_sz) * page_sz;
    void* mapped = ::mmap(nullptr, map_len, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) return false;
    struct MmapGuard {
        void* ptr;
        size_t len;
        ~MmapGuard() {
            if (ptr && ptr != MAP_FAILED) {
                (void)::madvise(ptr, len, MADV_DONTNEED);
                ::munmap(ptr, len);
            }
        }
    } map_guard{mapped, map_len};

    const uint8_t* base = reinterpret_cast<const uint8_t*>(mapped);
    PrefixCacheHeader hdr{};
    std::memcpy(&hdr, base, sizeof(hdr));
    bool is_v2 = false, is_aligned16 = false;
    if (!parse_micache_header(hdr, is_v2, is_aligned16) || !is_micache_v3(hdr) ||
        hdr.model_hash != compute_model_hash(I.info) || hdr.pos < 1u || hdr.pos > static_cast<uint32_t>(I.ctx_limit))
        return false;

    const size_t tok_bytes = static_cast<size_t>(hdr.pos) * sizeof(int);
    if (tok_bytes > file_size - sizeof(PrefixCacheHeader)) return false;
    size_t cursor = sizeof(PrefixCacheHeader) + tok_bytes;
    if (sizeof(MultimodalCacheMeta) > file_size - cursor) return false;
    MultimodalCacheMeta meta{};
    std::memcpy(&meta, base + cursor, sizeof(meta));
    cursor += sizeof(meta);
    if (meta.num_images != 0u) return false;
    if (sizeof(MicacheV3Ext) > file_size - cursor) return false;
    MicacheV3Ext v3_ext{};
    std::memcpy(&v3_ext, base + cursor, sizeof(v3_ext));
    cursor += sizeof(v3_ext);
    const size_t data_off = static_cast<size_t>(micache_align16(cursor));
    if (data_off > file_size || hdr.state_bytes != file_size - data_off) return false;
    if ((v3_ext.flags & MICACHE_V3_FLAG_HAS_CHECKSUM) == 0u) return false;
    const uint64_t ph = compute_micache_v3_hash(hdr, v3_ext, base + sizeof(PrefixCacheHeader), tok_bytes,
                                                meta, nullptr, 0, base + data_off, static_cast<size_t>(hdr.state_bytes));
    if (ph != v3_ext.payload_hash) return false;

    auto align16 = [](size_t v) -> size_t { return (v + 15ull) & ~15ull; };
    const size_t meta_sz = align16(sizeof(Q4DiskStateMeta));
    if (hdr.state_bytes < meta_sz) return false;
    Q4DiskStateMeta dm{};
    std::memcpy(&dm, base + data_off, sizeof(dm));
    const uint32_t cr = I.bd.qsa_dims.compress, id_dim = I.bd.qsa_dims.ID;
    const uint32_t want_tail = I.bd.qsa ? std::min(hdr.pos, cr) : 0u;
    uint32_t want_ple_hist_len = 0u;
    if (!I.ples.empty()) {
        std::vector<int64_t> tmp_h;
        bool tmp_v = false;
        I.ples[0]->get_host_state(tmp_h, tmp_v);
        want_ple_hist_len = static_cast<uint32_t>(tmp_h.size());
    }
    if (dm.version != 1u || dm.kv_bits != I.bd.kv_bits || dm.bkeys_f16 != (I.bd.bkeys_f16 ? 1u : 0u) ||
        dm.n_gdn != I.gdn.size() || dm.n_attn != I.kv.size() || dm.n_ple != I.ples.size() ||
        dm.ple_hist_len != want_ple_hist_len ||
        dm.ring_tail_rows != want_tail || (dm.mtp_on != 0u) != I.mtp.on || dm.mtp_pos > hdr.pos)
        return false;

    const size_t ple_meta_entry = align16(8ull + size_t(dm.ple_hist_len) * sizeof(int64_t));
    const size_t ple_meta_sz = I.ples.size() * ple_meta_entry;
    const size_t n_qsa_layers = I.kv.size() + (I.mtp.on && I.mtp_has_qsa ? 1u : 0u);
    const size_t ring_floats = n_qsa_layers * want_tail * id_dim;
    const size_t ring_sz = align16(ring_floats * sizeof(float));
    const size_t cs_bytes = size_t(I.bd.conv_kernel - 1u) * I.bd.C() * sizeof(float);
    const size_t ss_bytes = size_t(I.bd.Hv) * I.bd.Dv * I.bd.Dk * sizeof(float);
    const size_t elem_div = (I.bd.kv_bits == 16u) ? 1ull : ((I.bd.kv_bits == 8u) ? 2ull : 4ull);
    const size_t kv_active = (static_cast<size_t>(hdr.pos) * I.bd.Hkv * I.bd.Dh * sizeof(uint16_t)) / elem_div;
    const size_t sb_active = (I.bd.kv_bits < 16u)
        ? (static_cast<size_t>(hdr.pos) * I.bd.Hkv * (I.bd.Dh / 64u) * 2u * sizeof(uint16_t))
        : 0ull;
    const size_t bk_active = I.bd.qsa ? (static_cast<size_t>(hdr.pos / cr) * id_dim * (I.bd.bkeys_f16 ? 2ull : 4ull)) : 0ull;
    const size_t mtp_h_bytes = I.mtp.on ? (size_t(I.dims.HC) * I.dims.D * sizeof(float)) : 0ull;
    const size_t mtp_kv_active = I.mtp.on ? ((static_cast<size_t>(dm.mtp_pos) * I.bd.Hkv * I.bd.Dh * sizeof(uint16_t)) / elem_div) : 0ull;
    const size_t mtp_sb_active = (I.mtp.on && I.bd.kv_bits < 16u)
        ? (static_cast<size_t>(dm.mtp_pos) * I.bd.Hkv * (I.bd.Dh / 64u) * 2u * sizeof(uint16_t))
        : 0ull;
    const size_t mtp_bk_active = (I.mtp.on && I.bd.qsa && I.mtp_has_qsa)
        ? (static_cast<size_t>(dm.mtp_pos / cr) * id_dim * (I.bd.bkeys_f16 ? 2ull : 4ull))
        : 0ull;
    size_t expected = meta_sz + ple_meta_sz + ring_sz + I.gdn.size() * (cs_bytes + ss_bytes);
    for (const auto& p : I.ples) expected += align16(p->conv_state_bytes());
    expected += I.kv.size() * (2ull * kv_active + 2ull * sb_active + bk_active);
    if (I.mtp.on) expected += 2ull * mtp_h_bytes + 2ull * mtp_kv_active + 2ull * mtp_sb_active + mtp_bk_active;
    if (expected != hdr.state_bytes) return false;

    I.wait_mtp_step();
    I.mtp.commit = false;
    I.kv_pool.release_pages(I.active_kv_pages);
    I.prepare_kv_write(0, static_cast<int>(hdr.pos), /*is_mtp=*/false);
    if (I.mtp.on) {
        I.mtp_pool.release_pages(I.mtp_kv_pages);
        if (dm.mtp_pos > 0u) I.prepare_kv_write(0, static_cast<int>(dm.mtp_pos), /*is_mtp=*/true);
    }

    bool load_err = false;
    @autoreleasepool {
        id<MTLBuffer> stage = (data_off % 16u == 0u)
            ? [(id<MTLDevice>)I.ctx.device() newBufferWithBytesNoCopy:mapped length:map_len
                                                              options:MTLResourceStorageModeShared deallocator:nil]
            : nil;
        size_t base_off = data_off;
        if (!stage) {
            stage = I.ctx.alloc_shared_uninit(hdr.state_bytes);
            std::memcpy([stage contents], base + data_off, hdr.state_bytes);
            base_off = 0;
        }
        const size_t gpu_start = base_off + meta_sz + ple_meta_sz + ring_sz;
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)I.ctx.new_command_buffer();
        {
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            size_t boff = gpu_start;
            for (const q4m::GdnState& g : I.gdn) {
                [blit copyFromBuffer:stage sourceOffset:boff toBuffer:(id<MTLBuffer>)g.conv destinationOffset:0 size:cs_bytes];
                boff += cs_bytes;
                [blit copyFromBuffer:stage sourceOffset:boff toBuffer:(id<MTLBuffer>)g.ssm destinationOffset:0 size:ss_bytes];
                boff += ss_bytes;
            }
            for (auto& p : I.ples) {
                const size_t pb = p->conv_state_bytes();
                [blit copyFromBuffer:stage sourceOffset:boff toBuffer:(id<MTLBuffer>)p->conv_state_buf() destinationOffset:0 size:pb];
                boff += align16(pb);
            }
            boff += I.kv.size() * (2ull * kv_active + 2ull * sb_active + bk_active);
            if (I.mtp.on) {
                [blit copyFromBuffer:stage sourceOffset:boff toBuffer:(id<MTLBuffer>)I.mtp.hlast destinationOffset:0 size:mtp_h_bytes];
                boff += mtp_h_bytes;
                [blit copyFromBuffer:stage sourceOffset:boff toBuffer:(id<MTLBuffer>)I.mtp.hpend destinationOffset:0 size:mtp_h_bytes];
                boff += mtp_h_bytes;
            }
            [blit endEncoding];
        }
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            size_t koff = gpu_start + I.gdn.size() * (cs_bytes + ss_bytes);
            for (const auto& p : I.ples) koff += align16(p->conv_state_bytes());
            for (const q4m::KvCache& c : I.kv) {
                I.use_kv_slab_resources(enc, c, I.kv_pool.num_slabs(), true);
                I.br.encode_kv_paged_transfer(enc, c, I.buf_kv_pt, stage, koff, koff + kv_active, koff + 2ull * kv_active,
                                              koff + 2ull * kv_active + sb_active, koff + 2ull * kv_active + 2ull * sb_active,
                                              0u, hdr.pos, /*load=*/true, I.bd.qsa);
                koff += 2ull * kv_active + 2ull * sb_active + bk_active;
            }
            if (I.mtp.on && dm.mtp_pos > 0u) {
                koff += 2ull * mtp_h_bytes;
                I.use_kv_slab_resources(enc, I.mtp.kv, I.mtp_pool.num_slabs(), true);
                I.br.encode_kv_paged_transfer(enc, I.mtp.kv, I.buf_mtp_pt, stage, koff, koff + mtp_kv_active,
                                              koff + 2ull * mtp_kv_active, koff + 2ull * mtp_kv_active + mtp_sb_active,
                                              koff + 2ull * mtp_kv_active + 2ull * mtp_sb_active,
                                              0u, dm.mtp_pos, /*load=*/true, I.bd.qsa && I.mtp_has_qsa);
            }
            [enc endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error || cb.status != MTLCommandBufferStatusCompleted) load_err = true;
    }
    if (load_err) {
        reset();
        return false;
    }

    size_t hoff = data_off + meta_sz;
    for (size_t j = 0; j < I.ples.size(); ++j) {
        uint32_t v32 = 0;
        std::memcpy(&v32, base + hoff, 4);
        std::vector<int64_t> hist(dm.ple_hist_len);
        if (dm.ple_hist_len > 0) std::memcpy(hist.data(), base + hoff + 8, size_t(dm.ple_hist_len) * sizeof(int64_t));
        I.ples[j]->set_host_state(hist, v32 != 0u);
        hoff += ple_meta_entry;
    }
    if (ring_floats > 0) {
        std::vector<float> rtmp(ring_floats);
        std::memcpy(rtmp.data(), base + hoff, ring_floats * sizeof(float));
        I.copy_ring_tails_in(hdr.pos, rtmp.data());
    }

    out_tokens.resize(hdr.pos);
    std::memcpy(out_tokens.data(), base + sizeof(PrefixCacheHeader), tok_bytes);
    I.kv_pool.commit_tokens(I.active_kv_pages, 0, out_tokens.data(), static_cast<int>(hdr.pos), 0, 0);
    I.sync_page_table_gpu(false);
    if (I.mtp.on) {
        if (dm.mtp_pos > 0u) I.mtp_pool.commit_tokens(I.mtp_kv_pages, 0, out_tokens.data(), static_cast<int>(dm.mtp_pos), 0, 0);
        I.sync_page_table_gpu(true);
        I.mtp.pend = static_cast<int>(dm.mtp_pend);
        I.mtp.guess = dm.mtp_guess;
        I.mtp.d1 = dm.mtp_d1;
        I.mtp.c1 = dm.mtp_c1;
        I.mtp.n_seen = dm.mtp_n_seen;
        I.mtp.n_high = dm.mtp_n_high;
    }
    I.pos = static_cast<int>(hdr.pos);
    if (I.df.on) {
        I.df.kv_len = I.pos;
        I.df.ring_valid_from = I.pos;
        I.df.pending_commit = 0;
        I.df.n_seen = I.df.n_high = 0;
        I.df.note(out_tokens.data(), out_tokens.size());
    }
    I.token_history = out_tokens;
    I.rebuild_suffix_from_history();
    return true;
}

}  // namespace mi
