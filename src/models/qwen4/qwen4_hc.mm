// Qwen4 hyper-connection residual (layers.py GatedResidual, _inject; model.py tile and hyper_connection_mixer).
// Uses offline embedded shaders/tfc/tfc_hc_ple.metal (specialized via MTLFunctionConstantValues in init()).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "qwen4_parts.hpp"
#include "mometal_fc.h"
#include "compute_pass.hpp"
#include "metal_bind.hpp"
#include "metal_ctx.hpp"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace q4m {

namespace {

constexpr uint32_t HC_MAX_MR = 4u;

struct HcShape {
    uint32_t D = 2048;
    uint32_t HC = 4;
    uint32_t R = 256;
};

struct HcTune {
    uint32_t down_rb = 4;
    uint32_t down_sps = 4;
    uint32_t up_nsg = 8;
    uint32_t mm_down_bm = 64, mm_down_bm_s = 16, mm_down_bn = 32;
    uint32_t mm_up_bm = 64, mm_up_bm_s = 16, mm_up_bd = 8, mm_up_bd_s = 8;
    uint32_t mm_small_max = 48;
    uint32_t mm_target_tgs = 512;
    uint32_t mm_target_tgs_s = 256;
    uint32_t mm_min_steps = 4;
};

enum HcRole : int {
    HC_TILE = 0, HC_INJECT,
    HC_DOWNV_C1, HC_DOWNV_C2, HC_DOWNV_C3, HC_DOWNV_C4,
    HC_DOWNV_F1, HC_DOWNV_F2, HC_DOWNV_F3, HC_DOWNV_F4,
    HC_UPV1, HC_UPV2, HC_UPV3, HC_UPV4,
    HC_NORM_C, HC_NORM_F, HC_DOWN_MM_S, HC_REDUCE, HC_UP_MM_S,
    HC_NORM_CI,
    HC_DOWN_T, HC_UP_T,
    HC_NORM_M8, HC_NORM_CI8, HC_DOWN_C8, HC_DOWN_F8, HC_UP_M8,
    HC_DOWN_T288_C8, HC_DOWN_T288_F8, HC_UP_T288_M8,
    HC_DOWN_BF16_C1, HC_DOWN_BF16_F1, HC_UP_BF16_M1,
    HC_DOWNV_BF16_C1, HC_DOWNV_BF16_F1, HC_UPV_BF16_M1,
    HC_DOWNV_BF16_ST_C1, HC_DOWNV_BF16_ST_F1, HC_UPV_BF16_FAP_C1, HC_UPV_BF16_FAP_F1,
    HC_DOWN_BF16_C8, HC_DOWN_BF16_F8, HC_UP_BF16_M8,
    HC_DOWNV_BF16_M8_C, HC_DOWNV_BF16_M8_F, HC_UPV_BF16_M8,
    HC_DOWNV_Q8_ST_C1, HC_DOWNV_Q8_ST_F1, HC_UPV_Q8_FAP_C1, HC_UPV_Q8_FAP_F1,
    HC_DOWNV_Q8_M8_C, HC_DOWNV_Q8_M8_F, HC_UPV_Q8_M8,
    HC_DOWNV_Q8_M16_C, HC_DOWNV_Q8_M16_F, HC_UPV_Q8_M16,
    HC_DOWNV_Q8_ST_M8_C, HC_DOWNV_Q8_ST_M8_F, HC_UPV_Q8_FAP_M8_C, HC_UPV_Q8_FAP_M8_F,
    HC_DOWNV_Q8_ST_M16_C, HC_DOWNV_Q8_ST_M16_F, HC_UPV_Q8_FAP_M16_C, HC_UPV_Q8_FAP_M16_F,
    HC_DOWNV_Q8_ST_M32_C, HC_DOWNV_Q8_ST_M32_F, HC_UPV_Q8_FAP_M32_C, HC_UPV_Q8_FAP_M32_F,
    HC_DOWNV_BF16_M16_C, HC_DOWNV_BF16_M16_F, HC_UPV_BF16_M16,
    HC_DOWNV_BF16_ST_M32_C, HC_DOWNV_BF16_ST_M32_F, HC_UPV_BF16_FAP_M32_C, HC_UPV_BF16_FAP_M32_F,
    HC_INJ_BF16, HC_DOWN_BF16_T, HC_UP_BF16_T,
    HC_COUNT
};

struct HcGrid { uint32_t x = 1, y = 1, z = 1, threads = 32; };

bool hc_supported(const HcShape& s, const HcTune& t, std::string* why_not) {
    const char* bad = nullptr;
    if (s.D == 0 || s.HC == 0 || s.R == 0) bad = "zero dimension";
    else if (s.HC > 8u) bad = "HC > 8 not supported by offline TFC kernels";
    else if (s.D % 1024u != 0 || s.D > 8192u) bad = "D must be a multiple of 1024 (<= 8192)";
    else if (s.HC * s.D > 32768u) bad = "HC * D > 32768";
    else if (s.HC * t.down_sps > 32u) bad = "HC * down_sps > 32";
    else if (t.down_sps == 0 || s.D % (512u * t.down_sps) != 0) bad = "D % (512 * down_sps) != 0";
    else if (s.R < 64u || s.R > 512u || s.R % 64u != 0 || 32u % (s.R / 32u) != 0)
        bad = "R must be 64, 128, 256 or 512";
    else if (s.D % (t.up_nsg * (32u / (s.R / 32u))) != 0) bad = "D % (up_nsg * dps) != 0";
    else if (s.R % t.mm_down_bn != 0) bad = "R % mm_down_bn != 0";
    else if (64u % s.HC != 0 || s.D % (64u / s.HC) != 0) bad = "HC must divide 64 and 64 / HC divide D";
    if (bad == nullptr) return true;
    if (why_not != nullptr) *why_not = std::string("hc: ") + bad;
    return false;
}

bool hc_mm_small(const HcTune& t, uint32_t M) { return M <= t.mm_small_max; }

uint32_t hc_split_k_t(const HcShape& s, uint32_t M) {
    const uint32_t tiles = (s.R / 64u) * ((M + 63u) / 64u), K = s.HC * s.D;
    uint32_t sk = 1;
    while (tiles * sk * 2u <= 640u && K % (sk * 2u * 64u) == 0u && K / (sk * 2u) >= 512u) sk *= 2u;
    return sk;
}

uint32_t hc_split_k(const HcShape& s, const HcTune& t, uint32_t M) {
    const bool small = hc_mm_small(t, M);
    const uint32_t bm = small ? t.mm_down_bm_s : t.mm_down_bm, bk = 64u, min_cols = 64u * t.mm_min_steps;
    const uint32_t tiles = (s.R / t.mm_down_bn) * ((M + bm - 1u) / bm), K = s.HC * s.D;
    uint32_t sk = 1;
    const uint32_t target = small ? t.mm_target_tgs_s : t.mm_target_tgs;
    while (tiles * sk * 2u <= target && K % (sk * 2u * bk) == 0u && K / (sk * 2u) >= min_cols) sk *= 2u;
    return sk;
}

HcGrid hc_grid(int role, const HcShape& s, const HcTune& t, uint32_t M) {
    HcGrid g;
    const uint32_t elems = M * s.HC * (s.D / 4u);
    switch (role) {
        case HC_TILE:
        case HC_INJECT: g.threads = 256; g.x = (elems + 255u) / 256u; break;
        case HC_DOWNV_C1: case HC_DOWNV_C2: case HC_DOWNV_C3: case HC_DOWNV_C4:
            g.threads = s.HC * t.down_sps * 32u; g.x = (s.R + s.HC + t.down_rb - 1u) / t.down_rb; break;
        case HC_DOWNV_F1: case HC_DOWNV_F2: case HC_DOWNV_F3: case HC_DOWNV_F4:
            g.threads = s.HC * t.down_sps * 32u; g.x = (s.R + t.down_rb - 1u) / t.down_rb; break;
        case HC_UPV1: case HC_UPV2: case HC_UPV3: case HC_UPV4:
            g.threads = t.up_nsg * 32u;
            g.x = s.D / (t.up_nsg * (32u / (s.R / 32u)));
            break;
        case HC_NORM_C: case HC_NORM_F: case HC_NORM_CI: g.threads = 256; g.x = M; break;
        case HC_DOWN_T: g.threads = 128; g.x = s.R / 64u; g.y = (M + 63u) / 64u; g.z = hc_split_k_t(s, M); break;
        case HC_UP_T: g.threads = 128; g.x = s.D / (64u / s.HC); g.y = (M + 63u) / 64u; break;
        case HC_DOWN_MM_S: {
            const uint32_t bm = t.mm_down_bm_s;
            g.threads = 128; g.x = s.R / t.mm_down_bn; g.y = (M + bm - 1u) / bm; g.z = hc_split_k(s, t, M);
            break;
        }
        case HC_REDUCE: g.threads = 256; g.x = (M * s.R + 31u) / 32u; break;
        case HC_UP_MM_S: {
            const uint32_t bm = t.mm_up_bm_s;
            g.threads = 128; g.x = s.D / t.mm_up_bd_s; g.y = (M + bm - 1u) / bm;
            break;
        }
        case HC_NORM_M8: case HC_NORM_CI8: g.threads = 256; g.x = M * s.HC; break;
        case HC_DOWN_C8:
        case HC_DOWN_T288_C8: g.threads = 512; g.x = (s.R + s.HC + 7u) / 8u; break;
        case HC_DOWN_F8:
        case HC_DOWN_T288_F8: g.threads = 512; g.x = (s.R + 7u) / 8u; break;
        case HC_UP_M8:
        case HC_UP_T288_M8: g.threads = 32u * std::min<uint32_t>(s.R / 64u, 8u); g.x = s.D / 8u; break;
        case HC_UP_BF16_M8: g.threads = 128u; g.x = s.D / 32u; break;
        case HC_DOWN_BF16_C1: g.threads = 256u; g.x = (s.R + s.HC + 3u) / 4u; break;
        case HC_DOWN_BF16_F1: g.threads = 256u; g.x = (s.R + 3u) / 4u; break;
        case HC_DOWNV_BF16_C1: g.threads = s.HC * (s.HC <= 4u ? 2u : 1u) * 32u; g.x = (s.R + s.HC + 1u) / 2u; break;
        case HC_DOWNV_BF16_F1: g.threads = s.HC * (s.HC <= 4u ? 2u : 1u) * 32u; g.x = (s.R + 1u) / 2u; break;
        case HC_DOWNV_BF16_ST_C1: g.threads = (s.D >= 2048u ? 8u : 4u) * 32u; g.x = (s.R + s.HC + 3u) / 4u; g.y = s.HC; break;
        case HC_DOWNV_BF16_ST_F1: g.threads = (s.D >= 2048u ? 8u : 4u) * 32u; g.x = (s.R + 3u) / 4u; g.y = s.HC; break;
        case HC_UPV_BF16_FAP_C1:
        case HC_UPV_BF16_FAP_F1: g.threads = 128u; g.x = s.D / 4u; break;
        case HC_UP_BF16_M1:
        case HC_UPV_BF16_M1: g.threads = 256u; g.x = s.D / 8u; break;
        case HC_DOWN_BF16_C8: g.threads = 512u; g.x = (s.R + s.HC + 7u) / 8u; break;
        case HC_DOWN_BF16_F8: g.threads = 512u; g.x = (s.R + 7u) / 8u; break;
        case HC_DOWNV_BF16_M8_C: g.threads = 512u; g.x = (s.R + s.HC + 7u) / 8u; break;
        case HC_DOWNV_BF16_M8_F: g.threads = 512u; g.x = (s.R + 7u) / 8u; break;
        case HC_UPV_BF16_M8: g.threads = s.HC * 32u; g.x = s.D / 8u; break;
        case HC_DOWNV_Q8_ST_C1: g.threads = (s.D >= 2048u ? 4u : 2u) * 32u; g.x = (s.R + s.HC + 3u) / 4u; g.y = s.HC; break;
        case HC_DOWNV_Q8_ST_F1: g.threads = (s.D >= 2048u ? 4u : 2u) * 32u; g.x = (s.R + 3u) / 4u; g.y = s.HC; break;
        case HC_UPV_Q8_FAP_C1:
        case HC_UPV_Q8_FAP_F1: g.threads = 128u; g.x = s.D / 8u; break;
        case HC_DOWNV_Q8_M8_C: g.threads = 512u; g.x = (s.R + s.HC + 7u) / 8u; break;
        case HC_DOWNV_Q8_M8_F: g.threads = 512u; g.x = (s.R + 7u) / 8u; break;
        case HC_UPV_Q8_M8: g.threads = s.HC * 32u; g.x = s.D / 8u; break;
        case HC_DOWNV_Q8_M16_C: g.threads = 512u; g.x = (s.R + s.HC + 7u) / 8u; break;
        case HC_DOWNV_Q8_M16_F: g.threads = 512u; g.x = (s.R + 7u) / 8u; break;
        case HC_UPV_Q8_M16: g.threads = s.HC * 32u; g.x = s.D / 8u; break;
        case HC_DOWNV_Q8_ST_M8_C:
        case HC_DOWNV_Q8_ST_M16_C:
        case HC_DOWNV_Q8_ST_M32_C:
        case HC_DOWNV_BF16_ST_M32_C: g.threads = 128u; g.x = (s.R + s.HC + 7u) / 8u; g.y = s.HC; break;
        case HC_DOWNV_Q8_ST_M8_F:
        case HC_DOWNV_Q8_ST_M16_F:
        case HC_DOWNV_Q8_ST_M32_F:
        case HC_DOWNV_BF16_ST_M32_F: g.threads = 128u; g.x = (s.R + 7u) / 8u; g.y = s.HC; break;
        case HC_UPV_Q8_FAP_M8_C: case HC_UPV_Q8_FAP_M8_F:
        case HC_UPV_Q8_FAP_M16_C: case HC_UPV_Q8_FAP_M16_F:
        case HC_UPV_Q8_FAP_M32_C: case HC_UPV_Q8_FAP_M32_F:
        case HC_UPV_BF16_FAP_M32_C: case HC_UPV_BF16_FAP_M32_F: g.threads = s.HC * 32u; g.x = s.D / 8u; break;
        case HC_DOWNV_BF16_M16_C: g.threads = 512u; g.x = (s.R + s.HC + 7u) / 8u; break;
        case HC_DOWNV_BF16_M16_F: g.threads = 512u; g.x = (s.R + 7u) / 8u; break;
        case HC_UPV_BF16_M16: g.threads = s.HC * 32u; g.x = s.D / 8u; break;
        case HC_INJ_BF16: g.threads = 256u; g.x = M; g.y = s.HC; break;
        case HC_DOWN_BF16_T: g.threads = 128u; g.x = s.R / 64u; g.y = (M + 63u) / 64u; g.z = hc_split_k_t(s, M); break;
        case HC_UP_BF16_T: g.threads = 128u; g.x = s.D / (64u / s.HC); g.y = (M + 63u) / 64u; break;
        default: break;
    }
    return g;
}

id<MTLComputePipelineState> hc_tfc_pipeline(
    id<MTLDevice> dev, id<MTLLibrary> lib, const char* domain_tag, const std::string& name,
    const std::vector<std::pair<uint32_t, uint32_t>>& u32_consts,
    const std::vector<std::pair<uint32_t, bool>>& bool_consts,
    uint32_t imm_mask) {
    return (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
        dev, domain_tag, lib, name, u32_consts, bool_consts,
        mi::PipelineHints::immutable_buffers(imm_mask, /*tg_mult32=*/true));
}

int64_t numel(const mi::TensorView& t) { return t.numel(); }

}  // namespace

HcWeights load_hc(const mi::SafetensorsStore& st, const std::string& prefix) {
    HcWeights w;
    w.norm = st.get(prefix + ".hc_norm.weight");
    auto load_hc_mat = [&](const std::string& pfx) -> Q4W {
        if (st.has(pfx + ".scales")) return load_q4w(st, pfx);
        Q4W q;
        q.w = st.get(pfx + ".weight");
        if (q.w.dtype != mi::DType::BF16 || q.w.shape.size() != 2)
            throw std::runtime_error(pfx + ".weight: expected 2-D bf16 weight (or quantized with .scales)");
        q.out = static_cast<uint32_t>(q.w.shape[0]);
        q.in = static_cast<uint32_t>(q.w.shape[1]);
        q.bits = 16u;
        q.group_size = 0u;
        return q;
    };
    w.down = load_hc_mat(prefix + ".input_mix_weight_down");
    w.up = load_hc_mat(prefix + ".input_mix_weight_up");
    if (w.norm.dtype != mi::DType::BF16) throw std::runtime_error(prefix + ".hc_norm.weight: expected bf16");
    if (w.down.experts != 0 || w.up.experts != 0) throw std::runtime_error(prefix + ": expected 2-D mix weights");
    if (w.down.is_bf16() != w.up.is_bf16())
        throw std::runtime_error(prefix + ": mixed BF16/quantized down and up HyperConnection weights are not supported");
    if (numel(w.norm) != static_cast<int64_t>(w.down.in) || w.up.out != w.down.in || w.up.in > w.down.out)
        throw std::runtime_error(prefix + ": hc_norm / input_mix_weight_down / input_mix_weight_up shapes disagree");
    return w;
}

struct HyperConn::Impl {
    Dims d;
    HcShape shape;
    HcTune tune;
    uint32_t small_max = 2u;
    bool force_bf16 = false;
    id<MTLDevice> dev = nil;
    id<MTLComputePipelineState> pso[2][HC_COUNT] = {};   // [aligned]
    id<MTLBuffer> a = nil, rinv = nil, n = nil, part = nil, inj_dummy = nil;

    void dispatch(id<MTLComputeCommandEncoder> enc, int role, bool aligned, uint32_t M) const {
        const HcGrid g = hc_grid(role, shape, tune, M);
        [enc setComputePipelineState:pso[aligned ? 1 : 0][role]];
        [enc dispatchThreadgroups:MTLSizeMake(g.x, g.y, g.z) threadsPerThreadgroup:MTLSizeMake(g.threads, 1, 1)];
    }
    void dispatch_pass(mi::ComputePass& pass, int role, bool aligned, uint32_t M) const {
        const HcGrid g = hc_grid(role, shape, tune, M);
        pass.set_pipeline(pso[aligned ? 1 : 0][role]);
        pass.dispatch(MTLSizeMake(g.x, g.y, g.z), MTLSizeMake(g.threads, 1, 1));
    }
    static void barrier(id<MTLComputeCommandEncoder> enc) {
        if (enc.dispatchType == MTLDispatchTypeConcurrent) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    static bool aligned(const Q4W& q) {
        return (q.w.offset % 16u) == 0u && (!q.is_bf16() || ((q.in * 2u) % 16u) == 0u);
    }
    void check(const HcWeights& w, bool combine, uint32_t M) const {
        const uint32_t K = d.HC * d.D;
        if (M > d.max_rows) throw std::invalid_argument("HyperConn: M above Dims::max_rows");
        if (w.down.in != K || w.down.out != d.R + (combine ? d.HC : 0u) || w.up.in != d.R || w.up.out != K ||
            numel(w.norm) != static_cast<int64_t>(K) || w.norm.dtype != mi::DType::BF16)
            throw std::invalid_argument(combine ? "HyperConn::encode_mix: weight shapes do not match Dims"
                                                : "HyperConn::encode_final: weight shapes do not match Dims");
    }
    void mix(id<MTLComputeCommandEncoder> enc, const HcWeights& w, id<MTLBuffer> h, id<MTLBuffer> x, id<MTLBuffer> inject,
             uint32_t M, bool combine, id<MTLBuffer> y_inj = nil) const {
        check(w, combine, M);
        if (M == 0) return;
        mi::ComputePass pass(enc, enc.dispatchType == MTLDispatchTypeConcurrent);
        const uint32_t K = d.HC * d.D;
        const bool al_d = aligned(w.down), al_u = aligned(w.up);
        id<MTLBuffer> inj = combine ? inject : inj_dummy;
        if (w.down.is_bf16()) {
            const bool al_wn = ((w.norm.offset % 16u) == 0u);
            const bool use_q8 = !force_bf16 && w.down.tile.valid() && w.up.tile.valid();
            if (use_q8 && y_inj == nil) {
                if (M == 1u) {
                    const int dn_role = combine ? HC_DOWNV_Q8_ST_C1 : HC_DOWNV_Q8_ST_F1;
                    const int up_role = combine ? HC_UPV_Q8_FAP_C1  : HC_UPV_Q8_FAP_F1;
                    if (pso[al_wn ? 1 : 0][dn_role] != nil && pso[0][up_role] != nil) {
                        pass.bind_buffers({w.down.tile, h, w.norm, part, rinv});
                        pass.set_bytes(d.eps, 5);
                        dispatch_pass(pass, dn_role, al_wn, M);
                        pass.barrier();
                        pass.bind_buffers({w.up.tile, part, h, w.norm, rinv, x, inj});
                        dispatch_pass(pass, up_role, false, M);
                        return;
                    }
                } else if (M <= 32u) {
                    const int dn_st = (M <= 8u)  ? (combine ? HC_DOWNV_Q8_ST_M8_C  : HC_DOWNV_Q8_ST_M8_F)
                                    : (M <= 16u) ? (combine ? HC_DOWNV_Q8_ST_M16_C : HC_DOWNV_Q8_ST_M16_F)
                                                 : (combine ? HC_DOWNV_Q8_ST_M32_C : HC_DOWNV_Q8_ST_M32_F);
                    const int up_st = (M <= 8u)  ? (combine ? HC_UPV_Q8_FAP_M8_C  : HC_UPV_Q8_FAP_M8_F)
                                    : (M <= 16u) ? (combine ? HC_UPV_Q8_FAP_M16_C : HC_UPV_Q8_FAP_M16_F)
                                                 : (combine ? HC_UPV_Q8_FAP_M32_C : HC_UPV_Q8_FAP_M32_F);
                    if (pso[al_wn ? 1 : 0][dn_st] != nil && pso[0][up_st] != nil) {
                        pass.bind_buffers({w.down.tile, h, w.norm, part, rinv});
                        pass.set_bytes(M, 5);
                        pass.set_bytes(d.eps, 6);
                        dispatch_pass(pass, dn_st, al_wn, M);
                        pass.barrier();
                        pass.bind_buffers({w.up.tile, part, h, w.norm, rinv, x, inj});
                        pass.set_bytes(M, 7);
                        dispatch_pass(pass, up_st, false, M);
                        return;
                    }
                    if (M <= 16u) {
                        const bool m16 = (M > 8u);
                        const int dn_role = m16 ? (combine ? HC_DOWNV_Q8_M16_C : HC_DOWNV_Q8_M16_F)
                                                : (combine ? HC_DOWNV_Q8_M8_C  : HC_DOWNV_Q8_M8_F);
                        const int up_role = m16 ? HC_UPV_Q8_M16 : HC_UPV_Q8_M8;
                        if (pso[al_wn ? 1 : 0][dn_role] != nil && pso[0][up_role] != nil) {
                            pass.bind_buffers({w.down.tile, h, w.norm, a, inj, rinv});
                            pass.set_bytes(M, 6);
                            pass.set_bytes(d.eps, 7);
                            dispatch_pass(pass, dn_role, al_wn, M);
                            pass.barrier();
                            pass.bind_buffers({w.up.tile, a, h, w.norm, rinv, x});
                            pass.set_bytes(M, 6);
                            dispatch_pass(pass, up_role, false, M);
                            return;
                        }
                    }
                }
            }
            const bool al_dn = al_d && al_wn;
            if (M == 1u && y_inj == nil) {
                const int st_role = combine ? HC_DOWNV_BF16_ST_C1 : HC_DOWNV_BF16_ST_F1;
                const int up_role = combine ? HC_UPV_BF16_FAP_C1 : HC_UPV_BF16_FAP_F1;
                if (pso[al_dn ? 1 : 0][st_role] != nil && pso[al_u ? 1 : 0][up_role] != nil) {
                    pass.bind_buffers({w.down.w, h, w.norm, part, rinv});
                    pass.set_bytes(d.eps, 5);
                    dispatch_pass(pass, st_role, al_dn, M);
                    pass.barrier();
                    pass.bind_buffers({w.up.w, part, h, w.norm, rinv, x, inj});
                    dispatch_pass(pass, up_role, al_u, M);
                    return;
                }
                pass.bind_buffers({w.down.w, h, w.norm, a, rinv, inj});
                pass.set_bytes(d.eps, 6);
                dispatch_pass(pass, combine ? HC_DOWNV_BF16_C1 : HC_DOWNV_BF16_F1, al_d, M);
                pass.barrier();
                pass.bind_buffers({w.up.w, a, h, w.norm, rinv, x});
                dispatch_pass(pass, HC_UPV_BF16_M1, al_u, M);
                return;
            }
            if (M >= 2u && M <= 16u && y_inj == nil) {
                const bool m16 = (M > 8u);
                const int dn_role = m16 ? (combine ? HC_DOWNV_BF16_M16_C : HC_DOWNV_BF16_M16_F)
                                        : (combine ? HC_DOWNV_BF16_M8_C  : HC_DOWNV_BF16_M8_F);
                const int up_role = m16 ? HC_UPV_BF16_M16 : HC_UPV_BF16_M8;
                if (pso[al_dn ? 1 : 0][dn_role] != nil && pso[al_u ? 1 : 0][up_role] != nil) {
                    pass.bind_buffers({w.down.w, h, w.norm, a, inj, rinv});
                    pass.set_bytes(M, 6);
                    pass.set_bytes(d.eps, 7);
                    dispatch_pass(pass, dn_role, al_dn, M);
                    pass.barrier();
                    pass.bind_buffers({w.up.w, a, h, w.norm, rinv, x});
                    pass.set_bytes(M, 6);
                    dispatch_pass(pass, up_role, al_u, M);
                    return;
                }
            }
            if (M >= 17u && M <= 32u && y_inj == nil) {
                const int dn_role = combine ? HC_DOWNV_BF16_ST_M32_C : HC_DOWNV_BF16_ST_M32_F;
                const int up_role = combine ? HC_UPV_BF16_FAP_M32_C  : HC_UPV_BF16_FAP_M32_F;
                if (pso[al_dn ? 1 : 0][dn_role] != nil && pso[al_u ? 1 : 0][up_role] != nil) {
                    pass.bind_buffers({w.down.w, h, w.norm, part, rinv});
                    pass.set_bytes(M, 5);
                    pass.set_bytes(d.eps, 6);
                    dispatch_pass(pass, dn_role, al_dn, M);
                    pass.barrier();
                    pass.bind_buffers({w.up.w, part, h, w.norm, rinv, x, inj});
                    pass.set_bytes(M, 7);
                    dispatch_pass(pass, up_role, al_u, M);
                    return;
                }
            }
            pass.bind_buffers({h, w.norm, n});
            pass.set_bytes(d.eps, 3);
            if (y_inj != nil) pass.bind_buffers({y_inj, inj}, 4);
            dispatch_pass(pass, y_inj != nil ? HC_NORM_CI8 : HC_NORM_M8, false, M);
            pass.barrier();
            if (M == 1u) {
                pass.bind_buffers({w.down.w, n, a, inj});
                dispatch_pass(pass, combine ? HC_DOWN_BF16_C1 : HC_DOWN_BF16_F1, al_d, M);
                pass.barrier();
                pass.bind_buffers({w.up.w, a, n, x});
                dispatch_pass(pass, HC_UP_BF16_M1, al_u, M);
                return;
            }
            if (M <= 8u) {
                pass.bind_buffers({w.down.w, n, a, inj});
                pass.set_bytes(M, 4);
                dispatch_pass(pass, combine ? HC_DOWN_BF16_C8 : HC_DOWN_BF16_F8, al_d, M);
                pass.barrier();
                pass.bind_buffers({w.up.w, a, n, x});
                pass.set_bytes(M, 4);
                dispatch_pass(pass, HC_UP_BF16_M8, al_u, M);
                return;
            }
            const uint32_t sk = hc_split_k_t(shape, M);
            if (combine) {
                pass.bind_buffers({w.down.w, n, inj});
                pass.set_bytes(M, 3);
                dispatch_pass(pass, HC_INJ_BF16, al_d, M);
            }
            pass.bind_buffers({w.down.w, n, a});
            pass.set_bytes(M, 3);
            pass.bind_buffers({part}, 4);
            dispatch_pass(pass, HC_DOWN_BF16_T, al_d, M);
            pass.barrier();
            if (sk > 1u) {
                const uint32_t msk[2] = {M, sk};
                pass.bind_buffers({part, a});
                pass.set_bytes_raw(msk, sizeof(msk), 2);
                dispatch_pass(pass, HC_REDUCE, false, M);
                pass.barrier();
            }
            pass.bind_buffers({w.up.w, a, n, x});
            pass.set_bytes(M, 4);
            dispatch_pass(pass, HC_UP_BF16_T, al_u, M);
            return;
        }
        if (M <= small_max) {
            for (uint32_t m0 = 0; m0 < M; m0 += HC_MAX_MR) {
                const uint32_t mr = std::min<uint32_t>(HC_MAX_MR, M - m0);
                const int down = (combine ? HC_DOWNV_C1 : HC_DOWNV_F1) + static_cast<int>(mr - 1);
                const size_t h_off = static_cast<size_t>(m0) * K * 4u;
                const size_t i_off = combine ? static_cast<size_t>(m0) * d.HC * 4u : 0u;
                pass.bind_buffers({w.down.w, w.down.s, w.down.b, {h, h_off}, w.norm, a, rinv, {inj, i_off}});
                pass.set_bytes(d.eps, 8);
                dispatch_pass(pass, down, al_d, mr);
                pass.barrier();
                pass.bind_buffers({w.up.w, w.up.s, w.up.b, a, {h, h_off}, w.norm, rinv, {x, static_cast<size_t>(m0) * d.D * 2u}});
                dispatch_pass(pass, HC_UPV1 + static_cast<int>(mr - 1), al_u, mr);
                if (m0 + mr < M) pass.barrier();
            }
            return;
        }
        if (M <= 8u) {
            if (y_inj == nil && w.down.tile.valid() && w.up.tile.valid() &&
                pso[0][HC_DOWN_T288_C8] != nil && pso[0][HC_UP_T288_M8] != nil) {
                pass.bind_buffers({w.down.tile, h, w.norm, a, inj, rinv});
                pass.set_bytes(M, 6);
                pass.set_bytes(d.eps, 7);
                dispatch_pass(pass, combine ? HC_DOWN_T288_C8 : HC_DOWN_T288_F8, false, M);
                pass.barrier();
                pass.bind_buffers({w.up.tile, a, h, w.norm, rinv, x});
                pass.set_bytes(M, 6);
                dispatch_pass(pass, HC_UP_T288_M8, false, M);
                return;
            }
            pass.bind_buffers({h, w.norm, n});
            pass.set_bytes(d.eps, 3);
            if (y_inj != nil) pass.bind_buffers({y_inj, inj}, 4);
            dispatch_pass(pass, y_inj != nil ? HC_NORM_CI8 : HC_NORM_M8, false, M);
            pass.barrier();
            pass.bind_buffers({w.down.w, w.down.s, w.down.b, n, a, inj});
            pass.set_bytes(M, 6);
            dispatch_pass(pass, combine ? HC_DOWN_C8 : HC_DOWN_F8, al_d, M);
            pass.barrier();
            pass.bind_buffers({w.up.w, w.up.s, w.up.b, a, n, x});
            pass.set_bytes(M, 6);
            dispatch_pass(pass, HC_UP_M8, al_u, M);
            return;
        }
        const bool small = hc_mm_small(tune, M);
        const uint32_t sk = small ? hc_split_k(shape, tune, M) : hc_split_k_t(shape, M);
        pass.bind_buffers({h, w.norm, w.down.w, w.down.s, w.down.b, n, rinv, inj});
        pass.set_bytes(d.eps, 8);
        if (y_inj != nil) pass.bind_buffers({y_inj}, 9);
        dispatch_pass(pass, y_inj != nil ? HC_NORM_CI : (combine ? HC_NORM_C : HC_NORM_F), false, M);
        pass.barrier();
        pass.bind_buffers({w.down.w, w.down.s, w.down.b, n, a});
        pass.set_bytes(M, 5);
        pass.bind_buffers({part}, 6);
        dispatch_pass(pass, small ? HC_DOWN_MM_S : HC_DOWN_T, al_d, M);
        pass.barrier();
        if (sk > 1u) {
            const uint32_t msk[2] = {M, sk};
            pass.bind_buffers({part, a});
            pass.set_bytes_raw(msk, sizeof(msk), 2);
            dispatch_pass(pass, HC_REDUCE, false, M);
            pass.barrier();
        }
        if (small) {
            pass.bind_buffers({w.up.w, w.up.s, w.up.b, a, h, w.norm, rinv, x});
            pass.set_bytes(M, 8);
            dispatch_pass(pass, HC_UP_MM_S, al_u, M);
        } else {
            pass.bind_buffers({w.up.w, w.up.s, w.up.b, a, n, x});
            pass.set_bytes(M, 6);
            dispatch_pass(pass, HC_UP_T, al_u, M);
        }
    }
};

HyperConn::HyperConn() : impl_(std::make_unique<Impl>()) {}
HyperConn::~HyperConn() = default;

void HyperConn::init(id<MTLDevice> dev, const Dims& d) {
    Impl& I = *impl_;
    I.d = d;
    I.dev = dev;
    I.shape = HcShape{d.D, d.HC, d.R};
    if (const char* e = std::getenv("MOMETAL_HC_SMALL_MAX")) I.small_max = static_cast<uint32_t>(std::strtoul(e, nullptr, 10));
    if (const char* e = std::getenv("MOMETAL_HC_BF16"); e != nullptr && std::string(e) == "1") I.force_bf16 = true;
    std::string why;
    if (!hc_supported(I.shape, I.tune, &why)) throw std::invalid_argument("HyperConn::init: " + why);
    @autoreleasepool {
        bool want_m31 = (std::getenv("MOMETAL_HC_DISABLE_M31") == nullptr);
        if (want_m31) {
            if (@available(macOS 14.0, *)) {
                want_m31 = [dev supportsFamily:MTLGPUFamilyApple9];
            } else {
                want_m31 = false;
            }
        }
        id<MTLLibrary> lib = nil;
        bool has_m31 = false;
        if (want_m31) {
            lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_hc_ple_m31.metallib");
            has_m31 = (lib != nil);
        }
        if (lib == nil) {
            lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_hc_ple_m30.metallib");
        }
        if (lib == nil) throw std::runtime_error("HyperConn::init: embedded tfc_hc_ple metallib unavailable");
        const char* dom = has_m31 ? "tfc_hc_ple_m31" : "tfc_hc_ple";

        const uint32_t hc_cap = (d.HC <= 4u) ? 4u : 8u;
        const std::string hc_sfx = "_hc" + std::to_string(hc_cap);
        const uint32_t ni_full = (d.HC * d.D) / 1024u;
        const uint32_t ni_cap = (ni_full <= 8u) ? 8u : ((ni_full <= 16u) ? 16u : 32u);
        const uint32_t ni8 = d.D / 1024u;
        const uint32_t ni8_cap = (ni8 <= 2u) ? 2u : ((ni8 <= 4u) ? 4u : 8u);
        const uint32_t up_ks = std::min<uint32_t>(d.R / 64u, 8u);
        const std::vector<std::pair<uint32_t, uint32_t>> u32_dhc = {{mi::fc::FC_DIM_D, d.D}, {mi::fc::FC_HC_BRANCHES, d.HC}};
        std::vector<std::pair<uint32_t, uint32_t>> u32_all = {{mi::fc::FC_DIM_D, d.D}, {mi::fc::FC_HC_BRANCHES, d.HC}, {mi::fc::FC_DIM_N, d.R}};
        const std::vector<std::pair<uint32_t, uint32_t>> u32_bf16 = u32_all;
        if (d.q4_group_size != 64u) u32_all.emplace_back(mi::fc::FC_GROUP_SIZE, d.q4_group_size);
        const std::vector<std::pair<uint32_t, uint32_t>> u32_red = {{mi::fc::FC_HC_BRANCHES, d.HC}, {mi::fc::FC_DIM_N, d.R}};

        // Alignment-independent kernels
        id<MTLComputePipelineState> p_tile     = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_tile", u32_dhc, {}, 0u);
        id<MTLComputePipelineState> p_inject   = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_inject", u32_dhc, {}, 0u);
        id<MTLComputePipelineState> p_reduce   = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_reduce", u32_red, {}, 0u);
        id<MTLComputePipelineState> p_norm_c   = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_norm_c_ni" + std::to_string(ni_cap), u32_all, {}, 0x1Eu);
        id<MTLComputePipelineState> p_norm_f   = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_norm_f_ni" + std::to_string(ni_cap), u32_all, {}, 0x1Eu);
        id<MTLComputePipelineState> p_norm_ci  = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_norm_ci_ni" + std::to_string(ni_cap), u32_all, {}, 0x1Eu);
        id<MTLComputePipelineState> p_norm_m8  = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_norm_m8_ni" + std::to_string(ni8_cap), u32_dhc, {}, 0x2u);
        id<MTLComputePipelineState> p_norm_ci8 = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_norm_ci8_ni" + std::to_string(ni8_cap), u32_dhc, {}, 0x2u);
        id<MTLComputePipelineState> p_down_t288_c8 = nil, p_down_t288_f8 = nil, p_up_t288_m8 = nil;
        if (d.q4_group_size == 64u && !d.hc_bf16 && d.HC <= 4u && d.R == 256u && (d.D % 256u) == 0u) {
            p_down_t288_c8 = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_down_t288_m8", u32_all, {{mi::fc::FC_ADD_RESIDUAL, true}}, 0x5u);
            p_down_t288_f8 = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_down_t288_m8", u32_all, {{mi::fc::FC_ADD_RESIDUAL, false}}, 0x5u);
            p_up_t288_m8   = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_up_t288_m8_ks4" + hc_sfx, u32_all, {}, 0x9u);
            if ([p_down_t288_c8 maxTotalThreadsPerThreadgroup] < 512u ||
                [p_down_t288_f8 maxTotalThreadsPerThreadgroup] < 512u ||
                [p_up_t288_m8 maxTotalThreadsPerThreadgroup] < 128u) {
                p_down_t288_c8 = nil; p_down_t288_f8 = nil; p_up_t288_m8 = nil;
            }
        }
        const bool m31_bf16_st1_ok = has_m31 && (d.R == 256u) && ((d.D % 1024u) == 0u) && (d.HC <= 8u);
        const bool m31_bf16_m8_ok  = has_m31 && ((16u % d.HC) == 0u) && ((d.D % 64u) == 0u) && (d.HC <= 8u);
        const bool q8_m1_ok = ((d.D % 256u) == 0u) && (d.R >= 256u && d.R <= 512u && (d.R % 256u) == 0u) && (d.HC <= 8u);
        const bool q8_m8_ok = q8_m1_ok && ((16u % d.HC) == 0u);
        const uint32_t q8_dn1_th = (d.D >= 2048u ? 4u : 2u) * 32u;
        id<MTLComputePipelineState> p_q8_up1_c = nil, p_q8_up1_f = nil;
        id<MTLComputePipelineState> p_q8_up8 = nil, p_q8_up16 = nil;
        id<MTLComputePipelineState> p_q8_fap_c[3] = {}, p_q8_fap_f[3] = {};
        const char* q8_st_sfx[3] = {"m8", "m16", "m32"};
        if (q8_m1_ok) {
            p_q8_up1_c = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_upv_q8_fap_m1", u32_bf16, {{mi::fc::FC_ADD_RESIDUAL, true}}, 0x9u);
            p_q8_up1_f = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_upv_q8_fap_m1", u32_bf16, {{mi::fc::FC_ADD_RESIDUAL, false}}, 0x9u);
            if ([p_q8_up1_c maxTotalThreadsPerThreadgroup] < 128u ||
                [p_q8_up1_f maxTotalThreadsPerThreadgroup] < 128u) {
                p_q8_up1_c = nil; p_q8_up1_f = nil;
            }
            for (int k = 0; k < 3; ++k) {
                const std::string fn = std::string("tfc_hc_upv_q8_fap_") + q8_st_sfx[k];
                p_q8_fap_c[k] = hc_tfc_pipeline(dev, lib, dom, fn, u32_bf16, {{mi::fc::FC_ADD_RESIDUAL, true}}, 0x9u);
                p_q8_fap_f[k] = hc_tfc_pipeline(dev, lib, dom, fn, u32_bf16, {{mi::fc::FC_ADD_RESIDUAL, false}}, 0x9u);
                if ([p_q8_fap_c[k] maxTotalThreadsPerThreadgroup] < d.HC * 32u ||
                    [p_q8_fap_f[k] maxTotalThreadsPerThreadgroup] < d.HC * 32u) {
                    p_q8_fap_c[k] = nil; p_q8_fap_f[k] = nil;
                }
            }
        }
        if (q8_m8_ok) {
            p_q8_up8  = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_upv_q8_m8",  u32_bf16, {}, 0x9u);
            p_q8_up16 = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_upv_q8_m16", u32_bf16, {}, 0x9u);
            if ([p_q8_up8 maxTotalThreadsPerThreadgroup] < d.HC * 32u) p_q8_up8 = nil;
            if ([p_q8_up16 maxTotalThreadsPerThreadgroup] < d.HC * 32u) p_q8_up16 = nil;
        }
        for (int al = 0; al < 2; ++al) {
            const bool a16 = (al == 1);
            const std::vector<std::pair<uint32_t, bool>> b_al = {{mi::fc::FC_ALIGNED16, a16}};
            const std::vector<std::pair<uint32_t, bool>> b_al_c = {{mi::fc::FC_ALIGNED16, a16}, {mi::fc::FC_ADD_RESIDUAL, true}};
            const std::vector<std::pair<uint32_t, bool>> b_al_f = {{mi::fc::FC_ALIGNED16, a16}, {mi::fc::FC_ADD_RESIDUAL, false}};
            I.pso[al][HC_TILE]     = p_tile;
            I.pso[al][HC_INJECT]   = p_inject;
            I.pso[al][HC_REDUCE]   = p_reduce;
            I.pso[al][HC_NORM_C]   = p_norm_c;
            I.pso[al][HC_NORM_F]   = p_norm_f;
            I.pso[al][HC_NORM_CI]  = p_norm_ci;
            I.pso[al][HC_NORM_M8]  = p_norm_m8;
            I.pso[al][HC_NORM_CI8] = p_norm_ci8;
            I.pso[al][HC_DOWN_BF16_C1]  = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_down_bf16_m1",  u32_bf16, b_al_c, 0x1u);
            I.pso[al][HC_DOWN_BF16_F1]  = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_down_bf16_m1",  u32_bf16, b_al_f, 0x1u);
            I.pso[al][HC_DOWNV_BF16_C1] = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_downv_bf16_m1", u32_bf16, b_al_c, 0x5u);
            I.pso[al][HC_DOWNV_BF16_F1] = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_downv_bf16_m1", u32_bf16, b_al_f, 0x5u);
            I.pso[al][HC_UP_BF16_M1]    = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_up_bf16_m1",    u32_bf16, b_al,   0x1u);
            I.pso[al][HC_UPV_BF16_M1]   = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_upv_bf16_m1",   u32_bf16, b_al,   0x9u);
            if (m31_bf16_st1_ok) {
                I.pso[al][HC_DOWNV_BF16_ST_C1] = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_downv_bf16_st_m1", u32_bf16, b_al_c, 0x5u);
                I.pso[al][HC_DOWNV_BF16_ST_F1] = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_downv_bf16_st_m1", u32_bf16, b_al_f, 0x5u);
                I.pso[al][HC_UPV_BF16_FAP_C1]  = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_upv_bf16_fap_m1",  u32_bf16, b_al_c, 0x9u);
                I.pso[al][HC_UPV_BF16_FAP_F1]  = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_upv_bf16_fap_m1",  u32_bf16, b_al_f, 0x9u);
            }
            I.pso[al][HC_DOWN_BF16_C8]  = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_down_bf16_m8",  u32_bf16, b_al_c, 0x1u);
            I.pso[al][HC_DOWN_BF16_F8]  = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_down_bf16_m8",  u32_bf16, b_al_f, 0x1u);
            I.pso[al][HC_UP_BF16_M8]    = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_up_bf16_m8_nosmem" + hc_sfx, u32_bf16, b_al, 0x1u);
            if (m31_bf16_m8_ok) {
                id<MTLComputePipelineState> p_dn_c = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_downv_bf16_m8_m31", u32_bf16, b_al_c, 0x5u);
                id<MTLComputePipelineState> p_dn_f = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_downv_bf16_m8_m31", u32_bf16, b_al_f, 0x5u);
                id<MTLComputePipelineState> p_up   = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_upv_bf16_m8_m31",   u32_bf16, b_al,   0x9u);
                if ([p_dn_c maxTotalThreadsPerThreadgroup] >= 512u &&
                    [p_dn_f maxTotalThreadsPerThreadgroup] >= 512u &&
                    [p_up maxTotalThreadsPerThreadgroup] >= d.HC * 32u) {
                    I.pso[al][HC_DOWNV_BF16_M8_C] = p_dn_c;
                    I.pso[al][HC_DOWNV_BF16_M8_F] = p_dn_f;
                    I.pso[al][HC_UPV_BF16_M8]     = p_up;
                }
                id<MTLComputePipelineState> p_dn16_c = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_downv_bf16_m16_m31", u32_bf16, b_al_c, 0x5u);
                id<MTLComputePipelineState> p_dn16_f = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_downv_bf16_m16_m31", u32_bf16, b_al_f, 0x5u);
                id<MTLComputePipelineState> p_up16   = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_upv_bf16_m16_m31",   u32_bf16, b_al,   0x9u);
                if ([p_dn16_c maxTotalThreadsPerThreadgroup] >= 512u &&
                    [p_dn16_f maxTotalThreadsPerThreadgroup] >= 512u &&
                    [p_up16 maxTotalThreadsPerThreadgroup] >= d.HC * 32u) {
                    I.pso[al][HC_DOWNV_BF16_M16_C] = p_dn16_c;
                    I.pso[al][HC_DOWNV_BF16_M16_F] = p_dn16_f;
                    I.pso[al][HC_UPV_BF16_M16]     = p_up16;
                }
                id<MTLComputePipelineState> p_dn32_c = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_downv_bf16_st_m32_m31", u32_bf16, b_al_c, 0x5u);
                id<MTLComputePipelineState> p_dn32_f = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_downv_bf16_st_m32_m31", u32_bf16, b_al_f, 0x5u);
                id<MTLComputePipelineState> p_up32_c = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_upv_bf16_fap_m32_m31",  u32_bf16, b_al_c, 0x9u);
                id<MTLComputePipelineState> p_up32_f = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_upv_bf16_fap_m32_m31",  u32_bf16, b_al_f, 0x9u);
                if ([p_dn32_c maxTotalThreadsPerThreadgroup] >= 128u &&
                    [p_dn32_f maxTotalThreadsPerThreadgroup] >= 128u &&
                    [p_up32_c maxTotalThreadsPerThreadgroup] >= d.HC * 32u &&
                    [p_up32_f maxTotalThreadsPerThreadgroup] >= d.HC * 32u) {
                    I.pso[al][HC_DOWNV_BF16_ST_M32_C] = p_dn32_c;
                    I.pso[al][HC_DOWNV_BF16_ST_M32_F] = p_dn32_f;
                    I.pso[al][HC_UPV_BF16_FAP_M32_C]  = p_up32_c;
                    I.pso[al][HC_UPV_BF16_FAP_M32_F]  = p_up32_f;
                }
            }
            if (q8_m1_ok) {
                const int dn_c_roles[3] = {HC_DOWNV_Q8_ST_M8_C, HC_DOWNV_Q8_ST_M16_C, HC_DOWNV_Q8_ST_M32_C};
                const int dn_f_roles[3] = {HC_DOWNV_Q8_ST_M8_F, HC_DOWNV_Q8_ST_M16_F, HC_DOWNV_Q8_ST_M32_F};
                const int up_c_roles[3] = {HC_UPV_Q8_FAP_M8_C,  HC_UPV_Q8_FAP_M16_C,  HC_UPV_Q8_FAP_M32_C};
                const int up_f_roles[3] = {HC_UPV_Q8_FAP_M8_F,  HC_UPV_Q8_FAP_M16_F,  HC_UPV_Q8_FAP_M32_F};
                for (int k = 0; k < 3; ++k) {
                    if (p_q8_fap_c[k] == nil || p_q8_fap_f[k] == nil) continue;
                    const std::string fn = std::string("tfc_hc_downv_q8_st_") + q8_st_sfx[k];
                    id<MTLComputePipelineState> p_dn_c = hc_tfc_pipeline(dev, lib, dom, fn, u32_bf16, b_al_c, 0x5u);
                    id<MTLComputePipelineState> p_dn_f = hc_tfc_pipeline(dev, lib, dom, fn, u32_bf16, b_al_f, 0x5u);
                    if ([p_dn_c maxTotalThreadsPerThreadgroup] >= 128u && [p_dn_f maxTotalThreadsPerThreadgroup] >= 128u) {
                        I.pso[al][dn_c_roles[k]] = p_dn_c;
                        I.pso[al][dn_f_roles[k]] = p_dn_f;
                        I.pso[al][up_c_roles[k]] = p_q8_fap_c[k];
                        I.pso[al][up_f_roles[k]] = p_q8_fap_f[k];
                    }
                }
            }
            if (q8_m1_ok && p_q8_up1_c != nil && p_q8_up1_f != nil) {
                id<MTLComputePipelineState> p_dn_c = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_downv_q8_st_m1", u32_bf16, b_al_c, 0x5u);
                id<MTLComputePipelineState> p_dn_f = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_downv_q8_st_m1", u32_bf16, b_al_f, 0x5u);
                if ([p_dn_c maxTotalThreadsPerThreadgroup] >= q8_dn1_th && [p_dn_f maxTotalThreadsPerThreadgroup] >= q8_dn1_th) {
                    I.pso[al][HC_DOWNV_Q8_ST_C1] = p_dn_c;
                    I.pso[al][HC_DOWNV_Q8_ST_F1] = p_dn_f;
                    I.pso[al][HC_UPV_Q8_FAP_C1]  = p_q8_up1_c;
                    I.pso[al][HC_UPV_Q8_FAP_F1]  = p_q8_up1_f;
                }
            }
            if (q8_m8_ok && p_q8_up8 != nil) {
                id<MTLComputePipelineState> p_dn_c = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_downv_q8_m8", u32_bf16, b_al_c, 0x5u);
                id<MTLComputePipelineState> p_dn_f = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_downv_q8_m8", u32_bf16, b_al_f, 0x5u);
                if ([p_dn_c maxTotalThreadsPerThreadgroup] >= 512u && [p_dn_f maxTotalThreadsPerThreadgroup] >= 512u) {
                    I.pso[al][HC_DOWNV_Q8_M8_C] = p_dn_c;
                    I.pso[al][HC_DOWNV_Q8_M8_F] = p_dn_f;
                    I.pso[al][HC_UPV_Q8_M8]     = p_q8_up8;
                }
            }
            if (q8_m8_ok && p_q8_up16 != nil) {
                id<MTLComputePipelineState> p_dn16_c = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_downv_q8_m16", u32_bf16, b_al_c, 0x5u);
                id<MTLComputePipelineState> p_dn16_f = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_downv_q8_m16", u32_bf16, b_al_f, 0x5u);
                if ([p_dn16_c maxTotalThreadsPerThreadgroup] >= 512u && [p_dn16_f maxTotalThreadsPerThreadgroup] >= 512u) {
                    I.pso[al][HC_DOWNV_Q8_M16_C] = p_dn16_c;
                    I.pso[al][HC_DOWNV_Q8_M16_F] = p_dn16_f;
                    I.pso[al][HC_UPV_Q8_M16]     = p_q8_up16;
                }
            }
            I.pso[al][HC_INJ_BF16]      = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_inj_bf16",      u32_bf16, b_al,   0x1u);
            I.pso[al][HC_DOWN_BF16_T]   = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_down_bf16_t",   u32_bf16, b_al,   0x1u);
            I.pso[al][HC_UP_BF16_T]     = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_up_bf16_t",     u32_bf16, b_al,   0x1u);
            for (uint32_t mr = 1u; mr <= 4u; ++mr) {
                I.pso[al][HC_DOWNV_C1 + int(mr - 1u)] = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_downv_c" + std::to_string(mr), u32_all, b_al, 0x7u);
                I.pso[al][HC_DOWNV_F1 + int(mr - 1u)] = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_downv_f" + std::to_string(mr), u32_all, b_al, 0x7u);
                I.pso[al][HC_UPV1     + int(mr - 1u)] = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_upv_m" + std::to_string(mr) + hc_sfx, u32_all, b_al, 0x7u);
            }
            I.pso[al][HC_DOWN_MM_S] = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_down_mm_s", u32_all, b_al, 0x7u);
            I.pso[al][HC_UP_MM_S]   = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_up_mm_s" + hc_sfx, u32_all, b_al, 0x7u);
            I.pso[al][HC_DOWN_T]    = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_down_t", u32_all, b_al, 0x7u);
            I.pso[al][HC_UP_T]      = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_up_t", u32_all, b_al, 0x7u);
            I.pso[al][HC_DOWN_C8]   = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_down_m8", u32_all, {{mi::fc::FC_ALIGNED16, a16}, {mi::fc::FC_ADD_RESIDUAL, true}}, 0x7u);
            I.pso[al][HC_DOWN_F8]      = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_down_m8", u32_all, {{mi::fc::FC_ALIGNED16, a16}, {mi::fc::FC_ADD_RESIDUAL, false}}, 0x7u);
            I.pso[al][HC_UP_M8]        = hc_tfc_pipeline(dev, lib, dom, "tfc_hc_up_m8_ks" + std::to_string(up_ks) + hc_sfx, u32_all, b_al, 0x7u);
            I.pso[al][HC_DOWN_T288_C8] = p_down_t288_c8;
            I.pso[al][HC_DOWN_T288_F8] = p_down_t288_f8;
            I.pso[al][HC_UP_T288_M8]   = p_up_t288_m8;
        }
    }
    for (int al = 0; al < 2; ++al)
        for (int r = 0; r < HC_COUNT; ++r) {
            if (I.pso[al][r] == nil) continue;
            const HcGrid g = hc_grid(r, I.shape, I.tune, 1);
            if ([I.pso[al][r] maxTotalThreadsPerThreadgroup] < g.threads)
                throw std::runtime_error("HyperConn::init: pipeline allows fewer threads per threadgroup than its dispatch");
        }
    const size_t rows = std::max<uint32_t>(d.max_rows, 1u);
    const MTLResourceOptions opt = MTLResourceStorageModePrivate;
    I.a = [dev newBufferWithLength:rows * d.R * sizeof(float) options:opt];
    I.rinv = [dev newBufferWithLength:rows * d.HC * sizeof(float) options:opt];
    I.n = [dev newBufferWithLength:rows * d.HC * d.D * 2u options:opt];
    size_t part_floats = std::max<size_t>(1u, static_cast<size_t>(d.HC) * std::min<size_t>(rows, 32u) * ((d.R + d.HC + 3u) & ~3u));
    for (uint32_t M = I.small_max + 1; M <= d.max_rows; ++M)
        part_floats = std::max<size_t>(part_floats, size_t(std::max(hc_split_k(I.shape, I.tune, M), hc_split_k_t(I.shape, M))) * M * d.R);
    I.part = [dev newBufferWithLength:part_floats * sizeof(float) options:opt];
    I.inj_dummy = [dev newBufferWithLength:16 options:opt];
    if (I.a == nil || I.rinv == nil || I.n == nil || I.part == nil || I.inj_dummy == nil)
        throw std::runtime_error("HyperConn::init: scratch allocation failed");
}

void HyperConn::encode_tile(id<MTLComputeCommandEncoder> enc, id e, id h, uint32_t M) {
    const Impl& I = *impl_;
    if (M == 0) return;
    if (M > I.d.max_rows) throw std::invalid_argument("HyperConn::encode_tile: M above Dims::max_rows");
    bind_buffers(enc, {e, h});
    [enc setBytes:&M length:sizeof(uint32_t) atIndex:2];
    I.dispatch(enc, HC_TILE, false, M);
}

void HyperConn::encode_mix(id<MTLComputeCommandEncoder> enc, const HcWeights& w, id h, id x, id inject, uint32_t M) {
    impl_->mix(enc, w, (id<MTLBuffer>)h, (id<MTLBuffer>)x, (id<MTLBuffer>)inject, M, true);
}

void HyperConn::encode_inject(id<MTLComputeCommandEncoder> enc, id h, id y, id inject, uint32_t M) {
    const Impl& I = *impl_;
    if (M == 0) return;
    if (M > I.d.max_rows) throw std::invalid_argument("HyperConn::encode_inject: M above Dims::max_rows");
    bind_buffers(enc, {h, y, inject});
    [enc setBytes:&M length:sizeof(uint32_t) atIndex:3];
    I.dispatch(enc, HC_INJECT, false, M);
}

void HyperConn::encode_inject_mix(id<MTLComputeCommandEncoder> enc, const HcWeights& w, id h, id y, id x, id inject, uint32_t M) {
    Impl& I = *impl_;
    const bool al_wn = ((w.norm.offset % 16u) == 0u);
    const int q8_dn = (M == 1u) ? HC_DOWNV_Q8_ST_C1
                    : (M <= 8u) ? HC_DOWNV_Q8_ST_M8_C
                    : (M <= 16u) ? HC_DOWNV_Q8_ST_M16_C : HC_DOWNV_Q8_ST_M32_C;
    const int q8_up = (M == 1u) ? HC_UPV_Q8_FAP_C1
                    : (M <= 8u) ? HC_UPV_Q8_FAP_M8_C
                    : (M <= 16u) ? HC_UPV_Q8_FAP_M16_C : HC_UPV_Q8_FAP_M32_C;
    const bool use_q8 = w.down.is_bf16() && !I.force_bf16 && w.down.tile.valid() && w.up.tile.valid() && M >= 1u && M <= 32u &&
        ((I.pso[al_wn ? 1 : 0][q8_dn] != nil && I.pso[0][q8_up] != nil) ||
         (M >= 2u && M <= 8u && I.pso[al_wn ? 1 : 0][HC_DOWNV_Q8_M8_C] != nil && I.pso[0][HC_UPV_Q8_M8] != nil) ||
         (M >= 9u && M <= 16u && I.pso[al_wn ? 1 : 0][HC_DOWNV_Q8_M16_C] != nil && I.pso[0][HC_UPV_Q8_M16] != nil));
    const int dn_role = (M <= 8u) ? HC_DOWNV_BF16_M8_C : ((M <= 16u) ? HC_DOWNV_BF16_M16_C : HC_DOWNV_BF16_ST_M32_C);
    const int up_role = (M <= 8u) ? HC_UPV_BF16_M8     : ((M <= 16u) ? HC_UPV_BF16_M16     : HC_UPV_BF16_FAP_M32_C);
    const bool use_m31_bf16 = w.down.is_bf16() && M >= 2u && M <= 32u &&
        I.pso[Impl::aligned(w.down) && al_wn ? 1 : 0][dn_role] != nil &&
        I.pso[Impl::aligned(w.up) ? 1 : 0][up_role] != nil;
    if (M <= I.small_max || use_q8 || use_m31_bf16) {
        encode_inject(enc, h, y, inject, M);
        Impl::barrier(enc);
        I.mix(enc, w, (id<MTLBuffer>)h, (id<MTLBuffer>)x, (id<MTLBuffer>)inject, M, true);
        return;
    }
    if (M > I.d.max_rows) throw std::invalid_argument("HyperConn::encode_inject_mix: M above Dims::max_rows");
    I.mix(enc, w, (id<MTLBuffer>)h, (id<MTLBuffer>)x, (id<MTLBuffer>)inject, M, true, (id<MTLBuffer>)y);
}

void HyperConn::encode_final(id<MTLComputeCommandEncoder> enc, const HcWeights& w, id h, id x, uint32_t M) {
    impl_->mix(enc, w, (id<MTLBuffer>)h, (id<MTLBuffer>)x, nil, M, false);
}

}  // namespace q4m
