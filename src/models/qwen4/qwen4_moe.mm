// Qwen4 sparse MoE block (layers.py SparseMoeBlock): q4m::load_moe and q4m::Moe. Kernels come from src/kgen/kgen_moe.cpp.
//
// encode() records, with a buffer barrier (memoryBarrierWithScope: buffers) between dependent dispatches and none before
// the first or after the last, so it works in serial and concurrent encoders alike:
//   M <= 8 (decode):      router GEMV -> top-k -> gate/up GEMV per (token, expert) slot -> down per token, summed in
//                         slot order (4 dispatches)
//   8 < M <= 96 (GEMV):   router GEMM -> top-k -> bucket sort by expert (items of <= 8 rows) -> gate/up GEMV per item
//                         -> down GEMV per item -> reduce of each token's K + 1 slot outputs in slot order (6 dispatches)
//   M > 96 (tiled):       as above with items of <= 32 rows and simdgroup-matrix GEMMs for gate/up and down; from
//                         kTiled64MinRows rows, items of 64 rows (64-row tiles) and each expert's last 1..32 rows as
//                         an item of the 32-row kernels
// The shared expert is slot K of each token (expert index E in the kernels). Scratch buffers are owned by the Moe and
// sized for Dims::max_rows (about 43 MB at 512 rows); one Moe serves every layer as long as its encodes are ordered.
// encode() writes no buffer from the CPU: the 64-row path's shared-expert work items come from a table filled once in
// init() for every row count, so encodes of different row counts can be recorded while earlier ones run on the GPU.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "engine_rt.hpp"
#include "metal_bind.hpp"
#include "metal_ctx.hpp"
#include "mometal_fc.h"
#include "qwen4_parts.hpp"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace q4m {

namespace {

void expect(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error("qwen4 moe: " + what);
}

bool is_bf16(const mi::TensorView& t) { return t.dtype == mi::DType::BF16; }

void check_q4(const Q4W& q, const std::string& name, uint32_t experts, uint32_t out, uint32_t in) {
    const bool valid_w_dt = (q.w.dtype == mi::DType::U32) || (q.is_q25() && q.w.dtype == mi::DType::U8);
    expect(valid_w_dt && is_bf16(q.s) && is_bf16(q.b), name + ": expected U32/U8 weight and bf16 scales/biases");
    expect(q.experts == experts && q.out == out && q.in == in,
           name + ": shape [" + std::to_string(q.experts) + ", " + std::to_string(q.out) + ", " + std::to_string(q.in) + "], expected [" +
               std::to_string(experts) + ", " + std::to_string(out) + ", " + std::to_string(in) + "]");
    const size_t groups = static_cast<size_t>(experts ? experts : 1) * out * (in / q.group_size);
    expect(q.s.nbytes == groups * 2 && q.b.nbytes == groups * 2, name + ": scales/biases size");
    if (q.is_q25()) {
        expect(q.expert_meta.valid() && q.expert_meta.nbytes >= static_cast<size_t>(experts) * 4u,
               name + ": Q2.5 requires valid expert_meta [E] uint32 buffer");
    }
}

}  // namespace

MoeWeights load_moe(const mi::SafetensorsStore& st, const std::string& prefix) {
    MoeWeights w;
    w.router = st.get(prefix + ".gate.weight");
    expect(is_bf16(w.router) && w.router.shape.size() == 2, prefix + ".gate.weight: expected bf16 [E, D] (not quantized)");
    const uint32_t E = static_cast<uint32_t>(w.router.shape[0]), D = static_cast<uint32_t>(w.router.shape[1]);
    w.sh_gate = load_q4w(st, prefix + ".shared_expert.gate_proj", D);
    w.sh_up = load_q4w(st, prefix + ".shared_expert.up_proj", D);
    const uint32_t SI = w.sh_gate.out;
    w.sh_down = load_q4w(st, prefix + ".shared_expert.down_proj", SI);
    w.sh_router = load_q4w(st, prefix + ".shared_expert_gate", D);
    auto load_routed = [&](const std::string& pfx, uint32_t exp_out, uint32_t exp_in) -> Q4W {
        if (!st.has(pfx + ".weight")) {
            Q4W empty;
            empty.experts = E;
            empty.out = exp_out;
            empty.in = exp_in;
            return empty;
        }
        if (st.has(pfx + ".expert_meta")) {
            Q4W q;
            q.w = st.get(pfx + ".weight");
            q.s = st.get(pfx + ".scales");
            q.b = st.get(pfx + ".biases");
            q.expert_meta = st.get(pfx + ".expert_meta");
            q.experts = E;
            q.out = static_cast<uint32_t>(q.s.shape[1]);
            q.in = exp_in;
            q.group_size = q.in / static_cast<uint32_t>(q.s.shape[2]);
            q.bits = 25u;
            return q;
        }
        return load_q4w(st, pfx, exp_in);
    };
    w.gate = load_routed(prefix + ".switch_mlp.gate_proj", SI, D);
    w.up   = load_routed(prefix + ".switch_mlp.up_proj", SI, D);
    const uint32_t I = w.gate.out ? w.gate.out : SI;
    w.down = load_routed(prefix + ".switch_mlp.down_proj", D, I);
    if (w.gate.w.valid()) {
        check_q4(w.gate, prefix + ".switch_mlp.gate_proj", E, I, D);
        check_q4(w.up, prefix + ".switch_mlp.up_proj", E, I, D);
        check_q4(w.down, prefix + ".switch_mlp.down_proj", E, D, I);
    }
    check_q4(w.sh_gate, prefix + ".shared_expert.gate_proj", 0, SI, D);
    check_q4(w.sh_up, prefix + ".shared_expert.up_proj", 0, SI, D);
    check_q4(w.sh_down, prefix + ".shared_expert.down_proj", 0, D, SI);
    check_q4(w.sh_router, prefix + ".shared_expert_gate", 0, 1, D);
    return w;
}

namespace moe_detail {

constexpr uint32_t kTiled64MinRows = 128;   // M at or above this: the tiled path on 64-row work items (faster from 256 rows on
                                            // real activations, about the same at 128 where most items are small)
constexpr uint32_t kSharedEarlyRows = 512;  // M at or above this: the shared expert runs alongside the router and the sort

// The whole block; Moe::Impl holds one. Public so tests can read the intermediate buffers.
struct Core {
    id<MTLDevice> dev = nil;
    Dims d;
    MoeShape shape;
    id<MTLComputePipelineState> pso[MOE_COUNT] = {};
    id<MTLComputePipelineState> f_router1[3] = {}, f_gu[3] = {}, f_dn[4] = {};  // M=1..16 decode [0=a1, 1=a2, 2=a16, 3=routed_a16+sh_a2]
    id<MTLComputePipelineState> f_gu1[4] = {}, f_dn1[4] = {};                   // M=1 tuned decode (fused sh_gate/up + top-K) [0..3]
    id<MTLComputePipelineState> f_gu_small[3] = {};                             // M=2..4 fused-topk gate/up (R=1, NSG=8) [0=a1, 1=a2, 2=a16]
    // M = 2..16 multi-row router + shared-expert gate/up, specialized for MR in {2, 3, 4, 8, 16}.
    static constexpr uint32_t kRouterMBuckets = 5;
    static constexpr uint32_t kRouterMMr[kRouterMBuckets] = {2, 3, 4, 8, 16};
    id<MTLComputePipelineState> f_router_m[3][kRouterMBuckets] = {};
    id<MTLComputePipelineState> f_router_nb[3] = {};     // M = 3..8 register-direct MMA router + shared gate/up [0=a1, 1=a2, 2=a16]
    id<MTLComputePipelineState> f_router_nb_m16[3] = {}; // M = 9..16 register-direct MMA router + shared gate/up [0=a1, 1=a2, 2=a16]
    id<MTLComputePipelineState> f_router_nb_m32[3] = {}; // M = 17..32 register-direct MMA router + shared gate/up [0=a1, 1=a2, 2=a16]
    // Expert-grouped batched MoE (M = 4..32) + sh_down dedup + fused HC inject (2-bucket zero-spill split).
    id<MTLComputePipelineState> f_topk_bucket = nil;
    id<MTLComputePipelineState> f_gu_sm[3] = {};         // [0=a1, 1=a2, 2=a16], cnt=1..4, 0 B TG SRAM
    id<MTLComputePipelineState> f_gu_lg[3] = {};         // [0=a1, 1=a2, 2=a16], cnt>=5, MMA
    id<MTLComputePipelineState> f_dn_sm[3] = {};         // [0=a1, 1=a2, 2=a16], cnt=1..4, 0 B TG SRAM
    id<MTLComputePipelineState> f_dn_lg[3] = {};         // [0=a1, 1=a2, 2=a16], cnt>=5 (incl. sh_down), MMA
    id<MTLComputePipelineState> f_reduce_inj = nil, f_reduce_f32 = nil;
    uint32_t bucket_tg = 256u;
    // Its gate/up and down kernels: output rows per simdgroup and simdgroups per threadgroup.
    uint32_t gu_r = 2, gu_nsg = 4, dn_r = 4, dn_nsg = 4;
    uint32_t gu1_r = 1, gu1_nsg = 4, dn1_r = 2, dn1_nsg = 4;
    uint32_t gu_small_r = 1, gu_small_nsg = 8;
    // Scratch (shared storage, sized for d.max_rows rows).
    id<MTLBuffer> logits = nil;   // float [M, E]
    id<MTLBuffer> idx = nil;      // uint [M, K], ascending expert id per token
    id<MTLBuffer> wt = nil;       // float [M, K], softmax of the selected logits, in idx order
    id<MTLBuffer> sg = nil;       // float [M], sigmoid(shared_expert_gate x)
    id<MTLBuffer> sorted = nil;   // uint [M * (K + 1)] slot ids bucketed by expert (prefill)
    id<MTLBuffer> items = nil;    // uint4 [max_items] (expert, first sorted position, rows, 0) (prefill)
    id<MTLBuffer> nitems = nil;   // uint [2] item counts of the sort's lists (prefill)
    id<MTLBuffer> counts = nil;   // uint [2 * (E + 1)] rows and first sorted position per expert, shared last (prefill)
    id<MTLBuffer> mid = nil;      // half [M * (K + 1), I] SwiGLU outputs (decode: slot order; prefill/grouped: sorted order)
    id<MTLBuffer> slots = nil;    // half [M * (K + 1), D] raw expert outputs per slot (prefill/grouped)
    id<MTLBuffer> indirect_args = nil; // uint [6] indirect dispatch args: [0..2]=gu_grp, [3..5]=dn_grp
    // The 64-row path's shared-expert work items for every row count M in 1..max_rows, written once in init() and only
    // read after: sh_items uint4 at item sh_off[M] (ceil(M / 64) items: expert E, first slot M K + 64 j, rows), sh_nit
    // uint [max_rows + 1] their count.
    id<MTLBuffer> sh_items = nil, sh_nit = nil;
    id<MTLBuffer> dummy_meta = nil;
    std::vector<uint32_t> sh_off;
    uint32_t max_items = 0, small_items = 0;
    uint32_t sort_tg = MOE_SORT_TG;
    int force_path = 0;           // 0: by M; 1: decode path (M <= 32); 2: tiled prefill path; 3: grouped GEMV path;
                                  // 4: tiled prefill path on 64-row work items
    int force_grouped = -1;       // -1: follow mi::engine_rt().moe_batched; 0: per-slot; 1: grouped (M=4..32)
    int stop_after = 0;           // > 0: record only the first stop_after dispatches (stage timing in tests)

    void init(id<MTLDevice> device, const Dims& dims) {
        dev = device;
        d = dims;
        shape = MoeShape{d.D, d.E, d.K, d.I, d.SI, d.max_rows};
        expect(shape.SI == shape.I && shape.max_rows >= 1u, "moe: SI must equal I and max_rows >= 1");
        expect(shape.D % 1024u == 0u && shape.E % 64u == 0u && shape.E <= 256u && (1024u % shape.E) == 0u &&
               shape.K >= 1u && shape.K <= 16u && (shape.K % 4u) == 0u &&
               shape.I % 64u == 0u && shape.I <= 1024u && (32u % (shape.I / 32u)) == 0u &&
               (shape.K + 1u) * shape.I <= 12288u &&
               uint64_t(shape.max_rows) * shape.K <= 16384ull, "moe: unsupported MoE dimensions for offline TFC");
        @autoreleasepool {
            id<MTLLibrary> moe_lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_moe_m30.metallib");
            expect(moe_lib != nil, "embedded tfc_moe_m30.metallib unavailable");
            auto mk_tfc = [&](const std::string& fn_name, bool a16_v, bool with_a16, uint32_t imm_mask = 0u,
                              bool with_hc = false) -> id<MTLComputePipelineState> {
                std::vector<std::pair<uint32_t, uint32_t>> u32c = {
                    {mi::fc::FC_DIM_D, shape.D},
                    {mi::fc::FC_NUM_EXPERTS, shape.E},
                    {mi::fc::FC_TOP_K, shape.K},
                    {mi::fc::FC_DIM_INTER, shape.I},
                };
                if (with_hc) u32c.emplace_back(mi::fc::FC_HC_BRANCHES, d.HC);
                if (d.q4_group_size != 64u) u32c.emplace_back(mi::fc::FC_GROUP_SIZE, d.q4_group_size);
                const uint32_t r_gs = (d.moe_group_size != 0u) ? d.moe_group_size : d.q4_group_size;
                if (r_gs != d.q4_group_size) u32c.emplace_back(mi::fc::FC_MOE_ROUTED_GS, r_gs);
                const uint32_t r_bits = (d.moe_bits != 0u) ? d.moe_bits : 4u;
                if (r_bits != 4u) u32c.emplace_back(mi::fc::FC_MOE_ROUTED_BITS, r_bits);
                std::vector<std::pair<uint32_t, bool>> boolc;
                if (with_a16) boolc.emplace_back(mi::fc::FC_ALIGNED16, a16_v);
                return (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                    dev, "tfc_moe", moe_lib, fn_name, u32c, boolc,
                    mi::PipelineHints::immutable_buffers(imm_mask, /*tg_mult32=*/true));
            };
            const uint32_t epl = shape.E / 32u;
            const uint32_t epl_cap = (epl <= 2u) ? 2u : ((epl <= 4u) ? 4u : 8u);
            const uint32_t k_cap = (shape.K <= 4u) ? 4u : ((shape.K <= 8u) ? 8u : 16u);
            const std::string topk_fn = "tfc_moe_topk_epl" + std::to_string(epl_cap) + "_k" + std::to_string(k_cap);
            const uint32_t lpr = shape.I / 32u, rpp = 32u / lpr;
            const uint32_t dn1_r_eff = std::max(MOE_DN1_R, rpp);
            const uint32_t dnv_r_eff = std::max(MOE_DNV_R, rpp);
            const uint32_t np1 = dn1_r_eff / rpp;
            const uint32_t npv = dnv_r_eff / rpp;
            const bool dn1_small_smid = ((shape.K + 1u) * shape.I <= 4608u) && (np1 <= 1u);
            const std::string dn1_fn = dn1_small_smid ? "tfc_moe_dn1_np1_s4608"
                                                      : ("tfc_moe_dn1_np" + std::to_string(np1 <= 1u ? 1u : 2u));
            const bool dnv_small_smid = (8u * shape.I <= 4096u) && (npv <= 2u);
            const std::string dnv_fn = "tfc_moe_dnv_np" + std::to_string(npv <= 1u ? 1u : (npv <= 2u ? 2u : 4u)) +
                                       (dnv_small_smid ? "_s4096" : "");

            for (int a = 0; a < 2; ++a) {
                const bool al = (a == 0);
                pso[al ? MOE_ROUTER1_A16 : MOE_ROUTER1_U] = mk_tfc("tfc_moe_router1", al, true);
                pso[al ? MOE_ROUTERT_A16 : MOE_ROUTERT_U] = mk_tfc("tfc_moe_routert", al, true);
                pso[al ? MOE_TOPK_A16    : MOE_TOPK_U]    = mk_tfc(topk_fn,           al, true);
                pso[al ? MOE_GU1_A16     : MOE_GU1_U]     = mk_tfc("tfc_moe_gu1",     al, true);
                pso[al ? MOE_DN1_A16     : MOE_DN1_U]     = mk_tfc(dn1_fn,            al, true);
                pso[al ? MOE_GUT_A16     : MOE_GUT_U]     = mk_tfc("tfc_moe_gut",     al, true);
                pso[al ? MOE_DNT_A16     : MOE_DNT_U]     = mk_tfc("tfc_moe_dnt",     al, true);
                pso[al ? MOE_GUV_A16     : MOE_GUV_U]     = mk_tfc("tfc_moe_guv",     al, true);
                pso[al ? MOE_DNV_A16     : MOE_DNV_U]     = mk_tfc(dnv_fn,            al, true);
                pso[al ? MOE_GUT64_A16   : MOE_GUT64_U]   = mk_tfc("tfc_moe_gut64",   al, true);
                pso[al ? MOE_DNT64_A16   : MOE_DNT64_U]   = mk_tfc("tfc_moe_dnt64",   al, true);
            }
            const bool force_tg512 = (std::getenv("MOMETAL_QWEN4_TG512") != nullptr);
            sort_tg = MOE_SORT_TG;
            pso[MOE_SORT]   = mk_tfc("tfc_moe_sort_bm32", false, false);
            pso[MOE_SORT8]  = mk_tfc("tfc_moe_sort_bm8",  false, false);
            pso[MOE_SORT64] = mk_tfc("tfc_moe_sort_bm64", false, false);
            if (force_tg512 ||
                pso[MOE_SORT].maxTotalThreadsPerThreadgroup < sort_tg ||
                pso[MOE_SORT8].maxTotalThreadsPerThreadgroup < sort_tg ||
                pso[MOE_SORT64].maxTotalThreadsPerThreadgroup < sort_tg) {
                sort_tg = 512u;
                pso[MOE_SORT]   = mk_tfc("tfc_moe_sort_bm32_tg512", false, false);
                pso[MOE_SORT8]  = mk_tfc("tfc_moe_sort_bm8_tg512",  false, false);
                pso[MOE_SORT64] = mk_tfc("tfc_moe_sort_bm64_tg512", false, false);
            }
            pso[MOE_REDUCE] = mk_tfc("tfc_moe_reduce", false, false);

            for (int r = 0; r < MOE_COUNT; ++r) {
                const NSUInteger need = (r == MOE_SORT || r == MOE_SORT8 || r == MOE_SORT64) ? sort_tg
                                                                                             : (r == MOE_REDUCE ? MOE_RED_TG : 128);
                expect(pso[r].maxTotalThreadsPerThreadgroup >= need, "TFC MoE pipeline role " + std::to_string(r) + " allows fewer than " + std::to_string(need) + " threads");
            }

            // Decode path (M=1..8) specialized offline from tfc_moe_m30.metallib.
            dn1_r = std::max(2u, rpp);
            dn_r = std::max(4u, rpp);
            const uint32_t dec_np1 = dn1_r / rpp;
            const uint32_t dec_np  = dn_r / rpp;
            expect((dec_np1 == 1u || dec_np1 == 2u || dec_np1 == 4u) &&
                   (dec_np == 1u || dec_np == 2u || dec_np == 4u), "moe decode: unsupported NP");
            auto mk_dec = [&](const std::string& fn, bool a16_v, bool with_a16, uint32_t imm, NSUInteger need_t, bool with_hc = false) {
                id<MTLComputePipelineState> p = mk_tfc(fn, a16_v, with_a16, imm, with_hc);
                expect(p.maxTotalThreadsPerThreadgroup >= need_t, "pipeline " + fn);
                return p;
            };
            const bool has_router_nb = (shape.D % 512u == 0u && shape.E % 8u == 0u && shape.SI % 8u == 0u);
            const std::string dn1_base = "tfc_q4d_moe_dn_np" + std::to_string(dec_np1) + "_nsg" + std::to_string(dn1_nsg);
            const std::string dn_base  = "tfc_q4d_moe_dn_np" + std::to_string(dec_np) + "_nsg" + std::to_string(dn_nsg);
            for (int tier = 0; tier < 3; ++tier) {
                const bool a16_v = (tier == 2);
                const std::string sfx = (tier == 1) ? "_a2" : "";
                const bool has_a2_dn1 = (dec_np1 <= 2u) && (tier == 1);
                const bool has_a2_dn  = (dec_np <= 2u) && (tier == 1);
                f_router1[tier]    = mk_dec("tfc_q4d_moe_router1" + sfx, a16_v, true, 0x3F39u, 128);
                f_dn[tier]         = mk_dec(dn_base + (has_a2_dn ? "_a2" : ""), a16_v, true, 0x3Fu, 32 * dn_nsg, true);
                f_gu1[tier]        = mk_dec("tfc_q4d_moe_gu_sh1_r1_nsg4" + sfx, a16_v, true, 0xFFFu, 32 * gu1_nsg);
                f_dn1[tier]        = mk_dec(dn1_base + (has_a2_dn1 ? "_a2" : ""), a16_v, true, 0x3Fu, 32 * dn1_nsg, true);
                f_gu_small[tier]   = mk_dec("tfc_q4d_moe_gu_topk_r1_nsg8" + sfx, a16_v, true, 0x3Fu, 32 * gu_small_nsg);
                f_gu[tier]         = mk_dec("tfc_q4d_moe_gu_topk_r2_nsg4" + sfx, a16_v, true, 0x3Fu, 32 * gu_nsg);
                for (uint32_t bi = 0; bi < kRouterMBuckets; ++bi) {
                    const std::string r_fn = "tfc_q4d_moe_router_m" + std::to_string(kRouterMMr[bi]) +
                                             ((bi == 0u && tier == 1) ? "_a2" : "");
                    f_router_m[tier][bi] = mk_dec(r_fn, a16_v, true, 0x3F39u, 128);
                }
                if (has_router_nb) {
                    id<MTLComputePipelineState> p = mk_tfc("tfc_q4d_moe_router_nb" + sfx, a16_v, true, 0x3F39u, false);
                    if (p.maxTotalThreadsPerThreadgroup >= 256u) f_router_nb[tier] = p;
                    id<MTLComputePipelineState> p16 = mk_tfc("tfc_q4d_moe_router_nb_m16", a16_v, true, 0x3F39u, false);
                    if (p16.maxTotalThreadsPerThreadgroup >= 256u) f_router_nb_m16[tier] = p16;
                    id<MTLComputePipelineState> p32 = mk_tfc("tfc_q4d_moe_router_nb_m32" + sfx, a16_v, true, 0x3F39u, false);
                    if (p32.maxTotalThreadsPerThreadgroup >= 256u) f_router_nb_m32[tier] = p32;
                }
                f_gu_sm[tier] = mk_dec("tfc_q4d_moe_gu_sm" + sfx, a16_v, true, 0x3Fu, 128);
                f_gu_lg[tier] = mk_dec("tfc_q4d_moe_gu_lg" + sfx, a16_v, true, 0x3Fu, 128);
                f_dn_sm[tier] = mk_dec("tfc_q4d_moe_dn_sm" + sfx, a16_v, true, 0x3Fu, 128);
                f_dn_lg[tier] = mk_dec("tfc_q4d_moe_dn_lg" + sfx, a16_v, true, 0x3Fu, 128);
            }
            bucket_tg = 256u;
            f_topk_bucket = mk_tfc("tfc_q4d_moe_topk_bucket", false, false, 0x0u, false);
            expect(f_topk_bucket.maxTotalThreadsPerThreadgroup >= bucket_tg, "pipeline tfc_q4d_moe_topk_bucket");
            f_reduce_inj = mk_tfc("tfc_q4d_moe_reduce_inj", false, false, 0x0u, true);
            expect(f_reduce_inj.maxTotalThreadsPerThreadgroup >= MOE_RED_TG, "pipeline tfc_q4d_moe_reduce_inj");
            f_reduce_f32 = mk_tfc("tfc_q4d_moe_reduce_f32", false, false, 0x0u, false);
            expect(f_reduce_f32.maxTotalThreadsPerThreadgroup >= MOE_RED_TG, "pipeline tfc_q4d_moe_reduce_f32");
            mi::engine_rt().has_moe_batched.store(true, std::memory_order_relaxed);
            // Tier 3: routed weights 16B-aligned (e.g. MoeQuantCache) + shared expert 2B-aligned (donedynamics).
            f_gu1[3] = mk_dec("tfc_q4d_moe_gu_sh1_r1_nsg4_a2", true, true, 0xFFFu, 32 * gu1_nsg);
            f_dn1[3] = (dec_np1 <= 2u) ? mk_dec(dn1_base + "_a2", true, true, 0x3Fu, 32 * dn1_nsg, true) : f_dn1[1];
            f_dn[3]  = (dec_np  <= 2u) ? mk_dec(dn_base  + "_a2", true, true, 0x3Fu, 32 * dn_nsg, true) : f_dn[1];
        }
        const size_t R = d.max_rows, K = d.K, slots_n = R * (K + 1);
        max_items = std::max(moe_max_items(shape, d.max_rows, MOE_BM), moe_max_items(shape, d.max_rows, MOE_BMV));
        small_items = moe_max_items(shape, d.max_rows, MOE_BM64);   // the 64-row path's second list starts here
        max_items = std::max(max_items, small_items + d.E + 1);
        max_items = std::max(max_items, 2u * (d.E + 1u));
        auto buf = [&](size_t bytes) {
            id<MTLBuffer> b = [dev newBufferWithLength:(bytes < 16 ? 16 : bytes) options:MTLResourceStorageModeShared];
            expect(b != nil, "buffer allocation (" + std::to_string(bytes) + " bytes)");
            return b;
        };
        logits = buf(R * d.E * 4);
        idx = buf(R * K * 4);
        wt = buf(R * K * 4);
        sg = buf(R * 4);
        sorted = buf(slots_n * 4);
        items = buf(static_cast<size_t>(max_items) * 16);
        nitems = buf(32);
        counts = buf(2 * (d.E + 1) * 4);
        mid = buf(slots_n * d.I * 2);
        slots = buf(std::max(slots_n * d.D * 2, size_t(MOE_DECODE_MAX_ROWS) * (K + 1) * d.D * 4));
        indirect_args = buf(96);
        sh_off.assign(size_t(d.max_rows) + 2u, 0u);
        for (uint32_t m = 1; m <= d.max_rows; ++m) sh_off[m + 1] = sh_off[m] + (m + MOE_BM64 - 1) / MOE_BM64;
        sh_items = buf(size_t(sh_off[d.max_rows + 1]) * 16);
        sh_nit = buf((size_t(d.max_rows) + 1) * 4);
        dummy_meta = buf(std::max<size_t>(size_t(d.E) * 4u, 16u));
        std::memset([dummy_meta contents], 0, [dummy_meta length]);
        uint32_t* it = static_cast<uint32_t*>([sh_items contents]);
        uint32_t* nit = static_cast<uint32_t*>([sh_nit contents]);
        for (uint32_t m = 1; m <= d.max_rows; ++m) {
            nit[m] = sh_off[m + 1] - sh_off[m];
            for (uint32_t j = 0; j < nit[m]; ++j) {
                uint32_t* e = it + size_t(sh_off[m] + j) * 4;
                e[0] = d.E;
                e[1] = m * d.K + j * MOE_BM64;
                e[2] = std::min(MOE_BM64, m - j * MOE_BM64);
                e[3] = 0;
            }
        }
    }

    // Byte offsets of the weight words a kernel reads with 16-byte loads; true when all are 16-byte aligned.
    static bool a16(std::initializer_list<const mi::TensorView*> ts) {
        for (const mi::TensorView* t : ts)
            if (t->offset % 16 != 0) return false;
        return true;
    }
    static bool q4_a16(std::initializer_list<const Q4W*> qs) {
        for (const Q4W* q : qs)
            if ((q->w.offset & 15u) != 0u || (q->s.offset & 1u) != 0u || (q->b.offset & 1u) != 0u) return false;
        return true;
    }
    static bool q4_a2(std::initializer_list<const Q4W*> qs) {
        for (const Q4W* q : qs)
            if ((q->w.offset & 1u) != 0u || (q->s.offset & 1u) != 0u || (q->b.offset & 1u) != 0u) return false;
        return true;
    }
    static int q4_tier(std::initializer_list<const Q4W*> qs) {
        if (q4_a16(qs)) return 2;
        if (q4_a2(qs)) return 1;
        return 0;
    }

    void check_weights(const MoeWeights& w) const {
        expect(w.router.valid() && is_bf16(w.router) && w.router.shape.size() == 2 && w.router.shape[0] == d.E && w.router.shape[1] == d.D,
               "router shape does not match Dims");
        expect(w.gate.experts == d.E && w.gate.out == d.I && w.gate.in == d.D && w.up.experts == d.E && w.up.out == d.I && w.up.in == d.D &&
                   w.down.experts == d.E && w.down.out == d.D && w.down.in == d.I,
               "expert shapes do not match Dims");
        expect(w.sh_gate.out == d.SI && w.sh_gate.in == d.D && w.sh_up.out == d.SI && w.sh_up.in == d.D && w.sh_down.out == d.D &&
                   w.sh_down.in == d.SI && w.sh_router.out == 1 && w.sh_router.in == d.D,
               "shared expert shapes do not match Dims");
    }

    bool use_grouped_moe(uint32_t M, const MoeWeights& w) const {
        if (M < 4u || d.E > 256u || (d.E % 32u) != 0u || (d.D % 64u) != 0u || d.I != d.SI) return false;
        if (d.I < 128u || d.I > 1024u || (d.I & (d.I - 1u)) != 0u) return false;
        if (((M * d.K) & 3u) != 0u || (M * d.K) > 512u) return false;
        const uint32_t r_bits = (d.moe_bits != 0u) ? d.moe_bits : 4u;
        const uint32_t r_gs = (d.moe_group_size != 0u) ? d.moe_group_size : d.q4_group_size;
        if (r_bits != 4u && r_bits != 3u) return false;
        if (w.gate.expert_meta.valid() || w.up.expert_meta.valid() || w.down.expert_meta.valid()) return false;
        if (w.gate.bits != r_bits || w.up.bits != r_bits || w.down.bits != r_bits || w.sh_down.bits != 4u) return false;
        if (w.gate.group_size != r_gs || w.up.group_size != r_gs ||
            w.down.group_size != r_gs || w.sh_down.group_size != d.q4_group_size) return false;
        if (force_grouped >= 0) return force_grouped != 0;
        if (const char* env = std::getenv("MOMETAL_MOE_BATCHED")) {
            if (std::string(env) == "per-slot") return false;
            if (std::string(env) == "grouped") return true;
        }
        // For M <= 16, <=40 active Q4_g32 experts fit inside Apple M4 Max's 48 MiB SLC during each layer,
        // so 2-dispatch per-slot fused GEMV (0 SO traffic, 0 bucket/reduce) beats grouped MoE (10.40 vs 11.71 ms at M=16).
        // For M = 17..32 (Tree-24, Copy-32), 2-bucket grouped MoE + sh_down dedup wins strongly (1.08x at M=24, 1.31x at M=32 vs per-slot; ~2x vs kDecodeRows=16 fallback).
        if (M < 17u) return false;
        return mi::engine_rt().moe_batched.load(std::memory_order_relaxed) != static_cast<int>(mi::MoeBatched::PerSlot);
    }

    void encode(id<MTLComputeCommandEncoder> enc, const MoeWeights& w, id x, id y, uint32_t M) {
        if (M == 0) return;
        expect(M <= d.max_rows, "M = " + std::to_string(M) + " exceeds max_rows = " + std::to_string(d.max_rows));
        check_weights(w);
        const int path = force_path != 0 ? force_path
                                         : (M <= MOE_DECODE_MAX_ROWS ? 1
                                                                     : (M <= MOE_GEMV_MAX_ROWS ? 3 : (M < kTiled64MinRows ? 2 : 4)));
        const bool decode = (path == 1), t64 = (path == 4);
        expect(!decode || M <= MOE_DECODE_MAX_ROWS, "decode path takes at most 32 rows");
        const uint32_t rt = M, K = d.K;
        int n_disp = 0;
        auto barrier = [&]() { if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
        auto done = [&]() { return stop_after > 0 && ++n_disp >= stop_after; };
        auto tv = [&](const mi::TensorView& t, NSUInteger i) { [enc setBuffer:(id<MTLBuffer>)t.buffer offset:t.offset atIndex:i]; };
        auto meta_bind = [&](const Q4W& q, NSUInteger i) {
            if (q.expert_meta.valid()) tv(q.expert_meta, i);
            else [enc setBuffer:dummy_meta offset:0 atIndex:i];
        };
        auto q4 = [&](const Q4W& q, NSUInteger i) { tv(q.w, i); tv(q.s, i + 1); tv(q.b, i + 2); };
        auto b = [&](id<MTLBuffer> buf, NSUInteger i) { [enc setBuffer:buf offset:0 atIndex:i]; };
        auto pick = [&](int a16_role, bool aligned) { [enc setComputePipelineState:pso[aligned ? a16_role : a16_role + 1]]; };
        const MTLSize t128 = MTLSizeMake(128, 1, 1);
        if (decode && force_path == 0 && stop_after == 0 && use_grouped_moe(M, w)) {
            const int r_tier  = (a16({&w.router}) && q4_a16({&w.sh_router, &w.sh_gate, &w.sh_up})) ? 2
                              : ((((w.router.offset & 1u) == 0u) && q4_a2({&w.sh_router, &w.sh_gate, &w.sh_up})) ? 1 : 0);
            const int gu_tier = q4_tier({&w.gate, &w.up});
            const int dn_tier = q4_tier({&w.down, &w.sh_down});
            const bool have_router = (M >= 17u) ? (f_router_nb_m32[r_tier] != nil) : true;
            if (have_router && f_topk_bucket != nil && f_gu_sm[gu_tier] != nil && f_gu_lg[gu_tier] != nil &&
                f_dn_sm[dn_tier] != nil && f_dn_lg[dn_tier] != nil) {
                if (M >= 17u) {
                    [enc setComputePipelineState:f_router_nb_m32[r_tier]];
                    bind_buffers(enc, {w.router, x, logits, w.sh_router.w, w.sh_router.s, w.sh_router.b, sg});
                    [enc setBytes:&rt length:4 atIndex:7];
                    bind_buffers(enc, {w.sh_gate.w, w.sh_gate.s, w.sh_gate.b, w.sh_up.w, w.sh_up.s, w.sh_up.b, mid}, 8);
                    [enc dispatchThreadgroups:MTLSizeMake(d.E / 8u + 1u + d.SI / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else if (M >= 9u && f_router_nb_m16[r_tier] != nil) {
                    [enc setComputePipelineState:f_router_nb_m16[r_tier]];
                    bind_buffers(enc, {w.router, x, logits, w.sh_router.w, w.sh_router.s, w.sh_router.b, sg});
                    [enc setBytes:&rt length:4 atIndex:7];
                    bind_buffers(enc, {w.sh_gate.w, w.sh_gate.s, w.sh_gate.b, w.sh_up.w, w.sh_up.s, w.sh_up.b, mid}, 8);
                    [enc dispatchThreadgroups:MTLSizeMake(d.E / 8u + 1u + d.SI / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else if (M <= 8u && f_router_nb[r_tier] != nil) {
                    [enc setComputePipelineState:f_router_nb[r_tier]];
                    bind_buffers(enc, {w.router, x, logits, w.sh_router.w, w.sh_router.s, w.sh_router.b, sg});
                    [enc setBytes:&rt length:4 atIndex:7];
                    bind_buffers(enc, {w.sh_gate.w, w.sh_gate.s, w.sh_gate.b, w.sh_up.w, w.sh_up.s, w.sh_up.b, mid}, 8);
                    [enc dispatchThreadgroups:MTLSizeMake(d.E / 8u + 1u + d.SI / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    const uint32_t bi = (M <= 4u) ? 2u : (M <= 8u ? 3u : 4u);
                    [enc setComputePipelineState:f_router_m[r_tier][bi]];
                    bind_buffers(enc, {w.router, x, logits, w.sh_router.w, w.sh_router.s, w.sh_router.b, sg});
                    [enc setBytes:&rt length:4 atIndex:7];
                    bind_buffers(enc, {w.sh_gate.w, w.sh_gate.s, w.sh_gate.b, w.sh_up.w, w.sh_up.s, w.sh_up.b, mid}, 8);
                    [enc dispatchThreadgroups:MTLSizeMake(d.E / MOE_R1_ROWS + 1u + d.SI / 4u, 1, 1) threadsPerThreadgroup:t128];
                }
                barrier();
                const uint32_t brt[4] = {M, d.I / 4u, d.D / 32u, 0u};
                [enc setComputePipelineState:f_topk_bucket];
                bind_buffers(enc, {logits, idx, wt, sorted, items, nitems, indirect_args});
                [enc setBytes:brt length:sizeof(brt) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(bucket_tg, 1, 1)];
                barrier();
                [enc setComputePipelineState:f_gu_sm[gu_tier]];
                bind_buffers(enc, {w.gate.w, w.gate.s, w.gate.b, w.up.w, w.up.s, w.up.b, x, sorted, items, nitems, mid});
                [enc setBytes:&rt length:4 atIndex:11];
                [enc dispatchThreadgroupsWithIndirectBuffer:indirect_args indirectBufferOffset:0 threadsPerThreadgroup:t128];
                if (M >= 5u) {
                    [enc setComputePipelineState:f_gu_lg[gu_tier]];
                    [enc dispatchThreadgroupsWithIndirectBuffer:indirect_args indirectBufferOffset:12 threadsPerThreadgroup:t128];
                }
                barrier();
                [enc setComputePipelineState:f_dn_sm[dn_tier]];
                bind_buffers(enc, {w.down.w, w.down.s, w.down.b, w.sh_down.w, w.sh_down.s, w.sh_down.b, mid, sorted, items, nitems, slots});
                [enc setBytes:&rt length:4 atIndex:11];
                [enc dispatchThreadgroupsWithIndirectBuffer:indirect_args indirectBufferOffset:24 threadsPerThreadgroup:t128];
                if (M >= 5u) {
                    [enc setComputePipelineState:f_dn_lg[dn_tier]];
                    [enc dispatchThreadgroupsWithIndirectBuffer:indirect_args indirectBufferOffset:36 threadsPerThreadgroup:t128];
                }
                barrier();
                [enc setComputePipelineState:f_reduce_f32];
                b(slots, 0); b(wt, 1); b(sg, 2); [enc setBuffer:(id<MTLBuffer>)y offset:0 atIndex:3];
                [enc setBytes:&rt length:4 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((d.D / 4u + 63u) / 64u, M, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                return;
            }
        }
        const bool gu_al = q4_a16({&w.gate, &w.up, &w.sh_gate, &w.sh_up});
        const bool dn_al = q4_a16({&w.down, &w.sh_down});
        // The 64-row path runs the shared expert (every token, slots S.., items listed here) on its own: from
        // kSharedEarlyRows rows its gate/up alongside the router and its down alongside the sort, below that with the
        // routed experts' gate/up and down.
        const uint32_t n_sh = t64 ? (M + MOE_BM64 - 1) / MOE_BM64 : 0u;
        const bool sh_early = t64 && M >= kSharedEarlyRows;
        const size_t sh_it = size_t(sh_off[M]) * 16, sh_n = size_t(M) * 4;   // this M's items and count in the table
        auto shared_gu = [&]() {
            pick(MOE_GUT64_A16, gu_al);
            q4(w.gate, 0); q4(w.up, 3); q4(w.sh_gate, 6); q4(w.sh_up, 9);
            [enc setBuffer:(id<MTLBuffer>)x offset:0 atIndex:12]; b(sorted, 13);
            [enc setBuffer:sh_items offset:sh_it atIndex:14]; [enc setBuffer:sh_nit offset:sh_n atIndex:15]; b(mid, 16);
            [enc setBytes:&rt length:4 atIndex:17];
            meta_bind(w.gate, 18); meta_bind(w.up, 19);
            [enc dispatchThreadgroups:MTLSizeMake(d.I / 32, n_sh, 1) threadsPerThreadgroup:t128];
        };
        auto shared_dn = [&]() {
            pick(MOE_DNT64_A16, dn_al);
            q4(w.down, 0); q4(w.sh_down, 3);
            b(mid, 6); b(sorted, 7); [enc setBuffer:sh_items offset:sh_it atIndex:8]; [enc setBuffer:sh_nit offset:sh_n atIndex:9];
            b(slots, 10);
            [enc setBytes:&rt length:4 atIndex:11];
            meta_bind(w.down, 12);
            [enc dispatchThreadgroups:MTLSizeMake(d.D / 64, n_sh, 1) threadsPerThreadgroup:t128];
        };

        // Router logits.
        const bool r_al = a16({&w.router});
        if (decode && M <= 8u) {
            pick(MOE_ROUTER1_A16, r_al);
            tv(w.router, 0); [enc setBuffer:(id<MTLBuffer>)x offset:0 atIndex:1]; b(logits, 2);
            [enc setBytes:&rt length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(d.E / MOE_R1_ROWS, 1, 1) threadsPerThreadgroup:t128];
            if (done()) return;
        } else {
            pick(MOE_ROUTERT_A16, r_al);
            tv(w.router, 0); [enc setBuffer:(id<MTLBuffer>)x offset:0 atIndex:1]; b(logits, 2);
            [enc setBytes:&rt length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(d.E / MOE_RT_BN, (M + MOE_RT_BM - 1) / MOE_RT_BM, 1) threadsPerThreadgroup:t128];
            if (sh_early) shared_gu();
            if (done()) return;
        }
        barrier();
        // Top-K, softmax weights, shared gate.
        pick(MOE_TOPK_A16, q4_a16({&w.sh_router}));
        b(logits, 0); [enc setBuffer:(id<MTLBuffer>)x offset:0 atIndex:1]; q4(w.sh_router, 2); b(idx, 5); b(wt, 6); b(sg, 7);
        [enc setBytes:&rt length:4 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((M + MOE_TOPK_ROWS - 1) / MOE_TOPK_ROWS, 1, 1) threadsPerThreadgroup:t128];
        if (done()) return;
        barrier();

        if (decode) {
            pick(MOE_GU1_A16, gu_al);
            q4(w.gate, 0); q4(w.up, 3); q4(w.sh_gate, 6); q4(w.sh_up, 9);
            [enc setBuffer:(id<MTLBuffer>)x offset:0 atIndex:12]; b(idx, 13); b(mid, 14);
            [enc setBytes:&rt length:4 atIndex:15];
            meta_bind(w.gate, 16); meta_bind(w.up, 17);
            [enc dispatchThreadgroups:MTLSizeMake(d.I / (4 * MOE_GU1_R), M * (K + 1), 1) threadsPerThreadgroup:t128];
            if (done()) return;
            barrier();
            pick(MOE_DN1_A16, dn_al);
            q4(w.down, 0); q4(w.sh_down, 3);
            b(mid, 6); b(idx, 7); b(wt, 8); b(sg, 9); [enc setBuffer:(id<MTLBuffer>)y offset:0 atIndex:10];
            [enc setBytes:&rt length:4 atIndex:11];
            meta_bind(w.down, 12);
            const uint32_t rpp_dec = 32u / (d.I / 32u);
            const uint32_t dn1_r_eff = std::max(MOE_DN1_R, rpp_dec);
            [enc dispatchThreadgroups:MTLSizeMake(d.D / (4u * dn1_r_eff), M, 1) threadsPerThreadgroup:t128];
            return;
        }
        // Bucket the slots by expert (work items of up to 32 rows for the tiled path, 8 for the grouped GEMV path; for the
        // 64-row path, items of 64 rows and each expert's last 1..32 rows as a second list run by the 32-row kernels).
        const bool gv = (path == 3);
        [enc setComputePipelineState:pso[gv ? MOE_SORT8 : (t64 ? MOE_SORT64 : MOE_SORT)]];
        b(idx, 0); b(sorted, 1); b(items, 2); b(nitems, 3); b(counts, 4);
        [enc setBytes:&rt length:4 atIndex:5];
        if (t64) [enc setBuffer:items offset:small_items * 16 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(sort_tg, 1, 1)];
        if (sh_early) shared_dn();
        if (done()) return;
        barrier();
        // Grid bound on the work items; threadgroups past the sort's count return at once. The two lists of the 64-row
        // path write different rows of mid and slots, so their dispatches overlap.
        const uint32_t n_items = moe_max_items(shape, M, gv ? MOE_BMV : (t64 ? MOE_BM64 : MOE_BM));
        pick(gv ? MOE_GUV_A16 : (t64 ? MOE_GUT64_A16 : MOE_GUT_A16), gu_al);
        q4(w.gate, 0); q4(w.up, 3); q4(w.sh_gate, 6); q4(w.sh_up, 9);
        [enc setBuffer:(id<MTLBuffer>)x offset:0 atIndex:12]; b(sorted, 13); b(items, 14); b(nitems, 15); b(mid, 16);
        [enc setBytes:&rt length:4 atIndex:17];
        meta_bind(w.gate, 18); meta_bind(w.up, 19);
        [enc dispatchThreadgroups:MTLSizeMake(gv ? d.I / (4 * MOE_GUV_R) : (t64 ? d.I / 32 : d.I / MOE_GU_BN), n_items, 1)
            threadsPerThreadgroup:t128];
        if (t64) {
            pick(MOE_GUT_A16, gu_al);
            [enc setBuffer:items offset:small_items * 16 atIndex:14];
            [enc setBuffer:nitems offset:4 atIndex:15];
            [enc dispatchThreadgroups:MTLSizeMake(d.I / MOE_GU_BN, d.E + 1, 1) threadsPerThreadgroup:t128];
            if (!sh_early) shared_gu();
        }
        if (done()) return;
        barrier();
        pick(gv ? MOE_DNV_A16 : (t64 ? MOE_DNT64_A16 : MOE_DNT_A16), dn_al);
        q4(w.down, 0); q4(w.sh_down, 3);
        b(mid, 6); b(sorted, 7); b(items, 8); b(nitems, 9); b(slots, 10);
        [enc setBytes:&rt length:4 atIndex:11];
        meta_bind(w.down, 12);
        const uint32_t rpp_gv = 32u / (d.I / 32u);
        const uint32_t dnv_r_eff = std::max(MOE_DNV_R, rpp_gv);
        [enc dispatchThreadgroups:MTLSizeMake(gv ? d.D / (4u * dnv_r_eff) : (t64 ? d.D / 64 : d.D / MOE_DN_BN), n_items, 1)
            threadsPerThreadgroup:t128];
        if (t64) {
            pick(MOE_DNT_A16, dn_al);
            [enc setBuffer:items offset:small_items * 16 atIndex:8];
            [enc setBuffer:nitems offset:4 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(d.D / MOE_DN_BN, d.E + 1, 1) threadsPerThreadgroup:t128];
            if (!sh_early) shared_dn();
        }
        if (done()) return;
        barrier();
        [enc setComputePipelineState:pso[MOE_REDUCE]];
        b(slots, 0); b(wt, 1); b(sg, 2); [enc setBuffer:(id<MTLBuffer>)y offset:0 atIndex:3];
        [enc setBytes:&rt length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((d.D / 4 + MOE_RED_TG - 1) / MOE_RED_TG, M, 1)
            threadsPerThreadgroup:MTLSizeMake(MOE_RED_TG, 1, 1)];
    }

    void encode_routed(id<MTLComputeCommandEncoder> enc, const MoeWeights& w, id x, uint32_t M) {
        if (M == 0) return;
        expect(M >= kTiled64MinRows && M <= d.max_rows, "encode_routed M out of range");
        check_weights(w);
        const uint32_t rt = M;
        auto barrier = [&]() { if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
        auto tv = [&](const mi::TensorView& t, NSUInteger i) { [enc setBuffer:(id<MTLBuffer>)t.buffer offset:t.offset atIndex:i]; };
        auto meta_bind = [&](const Q4W& q, NSUInteger i) {
            if (q.expert_meta.valid()) tv(q.expert_meta, i);
            else [enc setBuffer:dummy_meta offset:0 atIndex:i];
        };
        auto q4 = [&](const Q4W& q, NSUInteger i) { tv(q.w, i); tv(q.s, i + 1); tv(q.b, i + 2); };
        auto b = [&](id<MTLBuffer> buf, NSUInteger i) { [enc setBuffer:buf offset:0 atIndex:i]; };
        auto pick = [&](int a16_role, bool aligned) { [enc setComputePipelineState:pso[aligned ? a16_role : a16_role + 1]]; };
        const MTLSize t128 = MTLSizeMake(128, 1, 1);
        const bool gu_al = q4_a16({&w.gate, &w.up, &w.sh_gate, &w.sh_up});
        const bool dn_al = q4_a16({&w.down, &w.sh_down});

        // Router logits.
        pick(MOE_ROUTERT_A16, a16({&w.router}));
        tv(w.router, 0); [enc setBuffer:(id<MTLBuffer>)x offset:0 atIndex:1]; b(logits, 2);
        [enc setBytes:&rt length:4 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(d.E / MOE_RT_BN, (M + MOE_RT_BM - 1) / MOE_RT_BM, 1) threadsPerThreadgroup:t128];
        barrier();

        // Top-K, softmax weights, shared gate.
        pick(MOE_TOPK_A16, q4_a16({&w.sh_router}));
        b(logits, 0); [enc setBuffer:(id<MTLBuffer>)x offset:0 atIndex:1]; q4(w.sh_router, 2); b(idx, 5); b(wt, 6); b(sg, 7);
        [enc setBytes:&rt length:4 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((M + MOE_TOPK_ROWS - 1) / MOE_TOPK_ROWS, 1, 1) threadsPerThreadgroup:t128];
        barrier();

        // Bucket sort (64-row items + 1..32-row small items; MOE_SORT64 excludes the shared expert).
        [enc setComputePipelineState:pso[MOE_SORT64]];
        b(idx, 0); b(sorted, 1); b(items, 2); b(nitems, 3); b(counts, 4);
        [enc setBytes:&rt length:4 atIndex:5];
        [enc setBuffer:items offset:small_items * 16 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(sort_tg, 1, 1)];
        barrier();

        // Routed gate/up (64-row + 32-row small list).
        const uint32_t n_items = moe_max_items(shape, M, MOE_BM64);
        pick(MOE_GUT64_A16, gu_al);
        q4(w.gate, 0); q4(w.up, 3); q4(w.sh_gate, 6); q4(w.sh_up, 9);
        [enc setBuffer:(id<MTLBuffer>)x offset:0 atIndex:12]; b(sorted, 13); b(items, 14); b(nitems, 15); b(mid, 16);
        [enc setBytes:&rt length:4 atIndex:17];
        meta_bind(w.gate, 18); meta_bind(w.up, 19);
        [enc dispatchThreadgroups:MTLSizeMake(d.I / 32, n_items, 1) threadsPerThreadgroup:t128];
        pick(MOE_GUT_A16, gu_al);
        [enc setBuffer:items offset:small_items * 16 atIndex:14];
        [enc setBuffer:nitems offset:4 atIndex:15];
        [enc dispatchThreadgroups:MTLSizeMake(d.I / MOE_GU_BN, d.E + 1, 1) threadsPerThreadgroup:t128];
        barrier();

        // Routed down (64-row + 32-row small list -> slots[0..M*K)).
        pick(MOE_DNT64_A16, dn_al);
        q4(w.down, 0); q4(w.sh_down, 3);
        b(mid, 6); b(sorted, 7); b(items, 8); b(nitems, 9); b(slots, 10);
        [enc setBytes:&rt length:4 atIndex:11];
        meta_bind(w.down, 12);
        [enc dispatchThreadgroups:MTLSizeMake(d.D / 64, n_items, 1) threadsPerThreadgroup:t128];
        pick(MOE_DNT_A16, dn_al);
        [enc setBuffer:items offset:small_items * 16 atIndex:8];
        [enc setBuffer:nitems offset:4 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(d.D / MOE_DN_BN, d.E + 1, 1) threadsPerThreadgroup:t128];
    }

    void encode_reduce(id<MTLComputeCommandEncoder> enc, id y, uint32_t M) {
        if (M == 0) return;
        const uint32_t rt = M;
        [enc setComputePipelineState:pso[MOE_REDUCE]];
        [enc setBuffer:slots offset:0 atIndex:0];
        [enc setBuffer:wt offset:0 atIndex:1];
        [enc setBuffer:sg offset:0 atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)y offset:0 atIndex:3];
        [enc setBytes:&rt length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((d.D / 4 + MOE_RED_TG - 1) / MOE_RED_TG, M, 1)
            threadsPerThreadgroup:MTLSizeMake(MOE_RED_TG, 1, 1)];
    }

    // The decode path (M <= 8) in three dispatches with zero standalone top-K barrier:
    //   M = 1:    homogeneous router + sh_router -> fused routed+shared gate/up + top-K (K+1 slots) -> down + HC inject
    //   M = 2..8: router + sh_router + shared gate/up -> fused top-K + routed gate/up -> down + HC inject
    // Same results as encode()'s decode path followed by HyperConn::encode_inject.
    bool encode_inject(id<MTLComputeCommandEncoder> enc, const MoeWeights& w, id x, id y, id h, id inject, uint32_t M) {
        if (M == 0 || M > MOE_DECODE_MAX_ROWS || force_path != 0 || stop_after != 0) return false;
        check_weights(w);
        const uint32_t rt = M, K = d.K;
        auto barrier = [&]() { if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; };
        auto meta_bind = [&](const Q4W& q, NSUInteger i) {
            if (q.expert_meta.valid()) [enc setBuffer:(id<MTLBuffer>)q.expert_meta.buffer offset:q.expert_meta.offset atIndex:i];
            else [enc setBuffer:dummy_meta offset:0 atIndex:i];
        };
        const int r_tier  = (a16({&w.router}) && q4_a16({&w.sh_router, &w.sh_gate, &w.sh_up})) ? 2
                          : ((((w.router.offset & 1u) == 0u) && q4_a2({&w.sh_router, &w.sh_gate, &w.sh_up})) ? 1 : 0);
        const int gu_tier = q4_tier({&w.gate, &w.up});
        const int dn_tier = q4_a16({&w.down, &w.sh_down}) ? 2
                          : ((q4_a16({&w.down}) && q4_a2({&w.sh_down})) ? 3
                          : (q4_a2({&w.down, &w.sh_down}) ? 1 : 0));
        if (M == 1u) {
            const int r1_tier = (a16({&w.router}) && q4_a16({&w.sh_router})) ? 2
                              : ((((w.router.offset & 1u) == 0u) && q4_a2({&w.sh_router})) ? 1 : 0);
            const int gu1_tier = q4_a16({&w.gate, &w.up, &w.sh_gate, &w.sh_up}) ? 2
                               : ((q4_a16({&w.gate, &w.up}) && q4_a2({&w.sh_gate, &w.sh_up})) ? 3
                               : (q4_a2({&w.gate, &w.up, &w.sh_gate, &w.sh_up}) ? 1 : 0));
            [enc setComputePipelineState:f_router1[r1_tier]];
            bind_buffers(enc, {w.router, x, logits, w.sh_router.w, w.sh_router.s, w.sh_router.b, sg});
            bind_buffers(enc, {w.sh_gate.w, w.sh_gate.s, w.sh_gate.b, w.sh_up.w, w.sh_up.s, w.sh_up.b, mid}, 8);
            [enc dispatchThreadgroups:MTLSizeMake(d.E / 4u + 1u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            barrier();
            [enc setComputePipelineState:f_gu1[gu1_tier]];
            bind_buffers(enc, {w.gate.w, w.gate.s, w.gate.b, w.up.w, w.up.s, w.up.b,
                               w.sh_gate.w, w.sh_gate.s, w.sh_gate.b, w.sh_up.w, w.sh_up.s, w.sh_up.b,
                               x, logits, mid});
            [enc setBytes:&rt length:4 atIndex:15];
            bind_buffers(enc, {idx, wt}, 16);
            meta_bind(w.gate, 18); meta_bind(w.up, 19);
            [enc dispatchThreadgroups:MTLSizeMake(d.I / (gu1_nsg * gu1_r), K + 1u, 1) threadsPerThreadgroup:MTLSizeMake(32 * gu1_nsg, 1, 1)];
            barrier();
            [enc setComputePipelineState:f_dn1[dn_tier]];
            bind_buffers(enc, {w.down.w, w.down.s, w.down.b, w.sh_down.w, w.sh_down.s, w.sh_down.b, mid, idx, wt, sg, y});
            [enc setBytes:&rt length:4 atIndex:11];
            bind_buffers(enc, {h, inject}, 12);
            meta_bind(w.down, 14);
            [enc dispatchThreadgroups:MTLSizeMake(d.D / (dn1_nsg * dn1_r), 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * dn1_nsg, 1, 1)];
            return true;
        }
        if (M >= 17u) {
            if (f_router_nb_m32[r_tier] == nil) return false;
            [enc setComputePipelineState:f_router_nb_m32[r_tier]];
            bind_buffers(enc, {w.router, x, logits, w.sh_router.w, w.sh_router.s, w.sh_router.b, sg});
            [enc setBytes:&rt length:4 atIndex:7];
            bind_buffers(enc, {w.sh_gate.w, w.sh_gate.s, w.sh_gate.b, w.sh_up.w, w.sh_up.s, w.sh_up.b, mid}, 8);
            [enc dispatchThreadgroups:MTLSizeMake(d.E / 8u + 1u + d.SI / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (M >= 9u && f_router_nb_m16[r_tier] != nil) {
            [enc setComputePipelineState:f_router_nb_m16[r_tier]];
            bind_buffers(enc, {w.router, x, logits, w.sh_router.w, w.sh_router.s, w.sh_router.b, sg});
            [enc setBytes:&rt length:4 atIndex:7];
            bind_buffers(enc, {w.sh_gate.w, w.sh_gate.s, w.sh_gate.b, w.sh_up.w, w.sh_up.s, w.sh_up.b, mid}, 8);
            [enc dispatchThreadgroups:MTLSizeMake(d.E / 8u + 1u + d.SI / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (M >= 3u && M <= 8u && f_router_nb[r_tier] != nil) {
            [enc setComputePipelineState:f_router_nb[r_tier]];
            bind_buffers(enc, {w.router, x, logits, w.sh_router.w, w.sh_router.s, w.sh_router.b, sg});
            [enc setBytes:&rt length:4 atIndex:7];
            bind_buffers(enc, {w.sh_gate.w, w.sh_gate.s, w.sh_gate.b, w.sh_up.w, w.sh_up.s, w.sh_up.b, mid}, 8);
            [enc dispatchThreadgroups:MTLSizeMake(d.E / 8u + 1u + d.SI / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            const uint32_t bi = (M <= 2u) ? 0u : (M <= 3u ? 1u : (M <= 4u ? 2u : (M <= 8u ? 3u : 4u)));
            const uint32_t router_tgs = (M == 2u) ? (d.E / 4u) : (d.E / MOE_R1_ROWS);
            [enc setComputePipelineState:f_router_m[r_tier][bi]];
            bind_buffers(enc, {w.router, x, logits, w.sh_router.w, w.sh_router.s, w.sh_router.b, sg});
            [enc setBytes:&rt length:4 atIndex:7];
            bind_buffers(enc, {w.sh_gate.w, w.sh_gate.s, w.sh_gate.b, w.sh_up.w, w.sh_up.s, w.sh_up.b, mid}, 8);
            [enc dispatchThreadgroups:MTLSizeMake(router_tgs + 1u + d.SI / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        barrier();
        const int g_dn_tier = (dn_tier == 3) ? 1 : dn_tier;
        if (use_grouped_moe(M, w) && f_topk_bucket != nil && f_gu_sm[gu_tier] != nil && f_gu_lg[gu_tier] != nil &&
            f_dn_sm[g_dn_tier] != nil && f_dn_lg[g_dn_tier] != nil && f_reduce_inj != nil) {
            const uint32_t brt[4] = {M, d.I / 4u, d.D / 32u, 0u};
            [enc setComputePipelineState:f_topk_bucket];
            bind_buffers(enc, {logits, idx, wt, sorted, items, nitems, indirect_args});
            [enc setBytes:brt length:sizeof(brt) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(bucket_tg, 1, 1)];
            barrier();
            [enc setComputePipelineState:f_gu_sm[gu_tier]];
            bind_buffers(enc, {w.gate.w, w.gate.s, w.gate.b, w.up.w, w.up.s, w.up.b, x, sorted, items, nitems, mid});
            [enc setBytes:&rt length:4 atIndex:11];
            [enc dispatchThreadgroupsWithIndirectBuffer:indirect_args indirectBufferOffset:0
                                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (M >= 5u) {
                [enc setComputePipelineState:f_gu_lg[gu_tier]];
                [enc dispatchThreadgroupsWithIndirectBuffer:indirect_args indirectBufferOffset:12
                                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            barrier();
            [enc setComputePipelineState:f_dn_sm[g_dn_tier]];
            bind_buffers(enc, {w.down.w, w.down.s, w.down.b, w.sh_down.w, w.sh_down.s, w.sh_down.b, mid, sorted, items, nitems, slots});
            [enc setBytes:&rt length:4 atIndex:11];
            [enc dispatchThreadgroupsWithIndirectBuffer:indirect_args indirectBufferOffset:24
                                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            if (M >= 5u) {
                [enc setComputePipelineState:f_dn_lg[g_dn_tier]];
                [enc dispatchThreadgroupsWithIndirectBuffer:indirect_args indirectBufferOffset:36
                                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            barrier();
            [enc setComputePipelineState:f_reduce_inj];
            bind_buffers(enc, {slots, wt, sg, y, h, inject});
            [enc setBytes:&rt length:4 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((d.D / 4u + 63u) / 64u, M, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            return true;
        }
        if (M <= 4u) {
            [enc setComputePipelineState:f_gu_small[gu_tier]];
            bind_buffers(enc, {w.gate.w, w.gate.s, w.gate.b, w.up.w, w.up.s, w.up.b, x, logits, mid});
            [enc setBytes:&rt length:4 atIndex:9];
            bind_buffers(enc, {idx, wt}, 10);
            meta_bind(w.gate, 12); meta_bind(w.up, 13);
            [enc dispatchThreadgroups:MTLSizeMake(d.I / (gu_small_nsg * gu_small_r), M * K, 1)
                threadsPerThreadgroup:MTLSizeMake(32 * gu_small_nsg, 1, 1)];
        } else {
            [enc setComputePipelineState:f_gu[gu_tier]];
            bind_buffers(enc, {w.gate.w, w.gate.s, w.gate.b, w.up.w, w.up.s, w.up.b, x, logits, mid});
            [enc setBytes:&rt length:4 atIndex:9];
            bind_buffers(enc, {idx, wt}, 10);
            meta_bind(w.gate, 12); meta_bind(w.up, 13);
            [enc dispatchThreadgroups:MTLSizeMake(d.I / (gu_nsg * gu_r), M * K, 1)
                threadsPerThreadgroup:MTLSizeMake(32 * gu_nsg, 1, 1)];
        }
        barrier();
        [enc setComputePipelineState:f_dn[dn_tier]];
        bind_buffers(enc, {w.down.w, w.down.s, w.down.b, w.sh_down.w, w.sh_down.s, w.sh_down.b, mid, idx, wt, sg, y});
        [enc setBytes:&rt length:4 atIndex:11];
        bind_buffers(enc, {h, inject}, 12);
        meta_bind(w.down, 14);
        [enc dispatchThreadgroups:MTLSizeMake(d.D / (dn_nsg * dn_r), M, 1) threadsPerThreadgroup:MTLSizeMake(32 * dn_nsg, 1, 1)];
        return true;
    }
};

}  // namespace moe_detail

struct Moe::Impl {
    moe_detail::Core core;
};

Moe::Moe() : impl_(std::make_unique<Impl>()) {}
Moe::~Moe() = default;

void Moe::init(id<MTLDevice> dev, const Dims& d) { impl_->core.init(dev, d); }

void Moe::encode(id<MTLComputeCommandEncoder> enc, const MoeWeights& w, id x, id y, uint32_t M) {
    impl_->core.encode(enc, w, x, y, M);
}

void Moe::encode_routed(id<MTLComputeCommandEncoder> enc, const MoeWeights& w, id x, uint32_t M) {
    impl_->core.encode_routed(enc, w, x, M);
}

id Moe::shared_slot_buf() const { return impl_->core.slots; }

size_t Moe::shared_slot_offset(uint32_t M) const {
    return static_cast<size_t>(M) * impl_->core.d.K * impl_->core.d.D * 2u;
}

void Moe::encode_reduce(id<MTLComputeCommandEncoder> enc, id y, uint32_t M) {
    impl_->core.encode_reduce(enc, y, M);
}

bool Moe::encode_inject(id<MTLComputeCommandEncoder> enc, const MoeWeights& w, id x, id y, id h, id inject, uint32_t M) {
    return impl_->core.encode_inject(enc, w, x, y, h, inject, M);
}

}  // namespace q4m
