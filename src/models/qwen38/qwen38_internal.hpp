// Internal shared parameter structs and inline helpers across qwen38_{load,forward,spec,state}.mm.
#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "qwen38.hpp"
#include "compute_pass.hpp"
#include "metal_bind.hpp"
#include "mometal_abi.h"
#include "mometal_fc.h"
#include "ane_builder.hpp"
#include "ane_policy.hpp"
#include "json.hpp"
#include "prefix_cache.hpp"
#include "state_bank.hpp"
#include "state_io.hpp"
#include "sampler.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>
#include <unordered_set>
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace mi {

static inline bool mometal_profile_enabled() {
    static const bool enabled = []() {
        const char* v = std::getenv("MOMETAL_PROFILE");
        return v && v[0] != '\0' && std::strcmp(v, "0") != 0;
    }();
    return enabled;
}

static inline uint32_t clamp_tg_width(id pso_id, uint32_t desired) {
    const uint32_t max_tg = static_cast<uint32_t>([(id<MTLComputePipelineState>)pso_id maxTotalThreadsPerThreadgroup]);
    return std::max<uint32_t>(32u, std::min<uint32_t>(desired, max_tg & ~31u));
}

// The parameter structs shared with the shaders (QmmParams, QmmSkParams, QmmSkNormParams, EmbedParams,
// NormParams, FullAttnParams, QuestParams, KvCopyPageParams, KvPagedTransferParams, VerifyCompactParams,
// DraftSampleParams, DraftBatchParams, UnifiedAttnParams, AneShareParams, BitScreenParams) are defined in
// shaders/mometal_abi.h, which the host code and the Metal shaders both include.
struct GdnConvParams { uint32_t M, C; };
struct GdnPrepParams { uint32_t M, Hk, Dk, Hv, C; float eps; };
struct GdnRecParams { uint32_t M, Hk, Hv, Dk, Dv, C; };
struct GdnNormParams { uint32_t M, Hv, Dv; float eps; };
struct ScatterEmbedParams { uint32_t count, D; };
struct MtpConcatParams { uint32_t M, D; float eps; uint32_t V; };
struct AnePackParams { uint32_t M, block_rows, D, PW, has_inv1; float eps; };
struct AneAddParams { uint32_t M, D, num_pieces; };
struct AneAddNormParams { uint32_t M, D, num_pieces; float eps; };
struct WideTreeRoPEParams {
    uint32_t depth_base_pos;
    uint32_t pad[3];
    uint16_t depth[192];
};
static_assert(sizeof(WideTreeRoPEParams) == 400, "WideTreeRoPEParams ABI must be 400 bytes");
struct MtpGatherParams {
    uint32_t B, D;
    float    eps;
    uint32_t V;
    uint32_t in_tok_idx[8];
    uint32_t in_hid_idx[8];
    uint32_t out_hid_idx[8];
};
static constexpr uint32_t GDN_REPLAY_FLAG_SKIP_Q_OUT      = 1u << 0;
static constexpr uint32_t GDN_REPLAY_FLAG_CONV_STATE_ONLY = 1u << 1;
struct PathReplayParams { uint32_t len, pre_pos, Hkv, D, kv_bits, pad0, pad1, pad2; uint32_t path[16]; };
struct GdnWyParams {
    uint32_t M, Hk, Hv, Dk, Dv, num_chunks, sr_salt, flags;
};
static_assert(sizeof(GdnWyParams) == 32, "GdnWyParams ABI must be 32 bytes");
struct GdnTreeWyParams {
    uint32_t M, Hk, Hv, Dk, Dv, v_stride, v_offset, slot_base, out_base, pad0, pad1, pad2;
    int32_t  parent[8];
    uint32_t mask[8];
};
static_assert(sizeof(GdnTreeWyParams) == 112, "GdnTreeWyParams ABI must be 112 bytes");
struct GdnTreeWyCommitParams {
    uint32_t len, Hk, Hv, Dk, Dv, k_slot_base, u_slot_base, sr_salt;
    uint16_t path[192];
};
static_assert(sizeof(GdnTreeWyCommitParams) == 416, "GdnTreeWyCommitParams ABI must be 416 bytes");
struct GdnTreeWy64Params {
    uint32_t M, Hk, Hv, Dk, Dv, v_stride, v_offset, slot_base, out_base, pad0, pad1, pad2;
    int16_t  parent[64];
    uint64_t mask64[64];
};
static_assert(sizeof(GdnTreeWy64Params) == 688, "GdnTreeWy64Params ABI must be 688 bytes");
struct AneBufAddNormParams {
    uint32_t M, D, num_pieces, stride_half0, stride_half1;
    float    eps;
    uint32_t tok_offset, pad0;
};
static_assert(sizeof(AneBufAddNormParams) == 32, "AneBufAddNormParams ABI must be 32 bytes");
struct AneBufPackParams {
    uint32_t M, D, PW, block_rows, stride_half, has_inv1;
    float    eps;
    uint32_t tok_offset;
};
static_assert(sizeof(AneBufPackParams) == 32, "AneBufPackParams ABI must be 32 bytes");
struct DFlashNormParams { uint32_t M, D; float eps; };
struct DFlashConvParams { uint32_t M, D, group_size, stage; };
struct DFlashConvNormParams { uint32_t M, D, group_size, stage, norm_row_start; float eps; };
struct DFlashSkNormParams { uint32_t M, D, sk; float eps; };
struct DFlashSkConvNormParams { uint32_t M, D, group_size, stage, norm_row_start, sk; float eps; };
struct DFlashKvWriteParams { uint32_t M, Hkv, D, pos_start, window; float rope_theta, eps; int32_t rope_offset; };
struct DFlashQkvPrepParams { uint32_t M, Hq, Hkv, D, pos_start; float rope_theta, eps; int32_t rope_offset; };
struct DFlashTopKParams { uint32_t M, V, K, num_chunks; };
struct DFlashCaptureParams { uint32_t M, D, num_targets, slot_idx, src_row_off, dst_row_off; };
struct DFlashHiddenProjParams { uint32_t M, R, D; };

using blocks::UATTN_FLAG_HAS_GATE;
using blocks::UATTN_FLAG_OUT_F16;
using blocks::UATTN_FLAG_Q_HALF_H8;
using blocks::UATTN_FLAG_PAGE_COUNTS;
using blocks::UATTN_FLAG_Q_F16;
using blocks::choose_split_kv;

static inline uint32_t kv_bits_to_quant_mode(int bits) {
    return blocks::kv_bits_to_quant_mode(static_cast<uint32_t>(bits));
}

template <typename Q4T>
static inline blocks::Q4MatRef as_q4_ref(const Q4T& w) noexcept {
    return blocks::Q4MatRef{w.w, w.s, w.b, w.out_dim, w.in_dim, w.tile};
}

template<typename TreeT>
static inline void fill_dag_masks_from_tree(
    const TreeT& tp, uint32_t* dst, uint32_t& out_min_q_pos, uint32_t& out_max_kv_pos
) {
    const uint32_t n = std::min<uint32_t>(tp.n_nodes, 16u);
    uint32_t mn_qp = (n > 0u) ? UINT32_MAX : tp.mask_base_pos;
    uint32_t mx_kv = (tp.mask_base_pos > 0u) ? (tp.mask_base_pos - 1u) : 0u;
    for (uint32_t qt = 0u; qt < n; ++qt) {
        const uint32_t m = tp.mask[qt];
        uint32_t max_kv = (tp.mask_base_pos > 0u) ? (tp.mask_base_pos - 1u) : 0u;
        if (m != 0u) {
            const uint32_t highest_bit = 31u - static_cast<uint32_t>(__builtin_clz(m));
            max_kv = tp.mask_base_pos + highest_bit;
        }
        const uint32_t seq_qp = tp.mask_base_pos + tp.depth[qt];
        mn_qp = std::min(mn_qp, seq_qp);
        mx_kv = std::max(mx_kv, max_kv);
        uint32_t* row = dst + static_cast<size_t>(qt) * 8u;
        row[0] = max_kv;
        row[1] = seq_qp;
        row[2] = m;
        row[3] = 0u;
        row[4] = 0u;
        row[5] = 0u;
        row[6] = 0u;
        row[7] = 0u;
    }
    out_min_q_pos  = mn_qp;
    out_max_kv_pos = mx_kv;
}

static inline AneShareParams make_ane_share_params(const AneShareLayer& sl, uint32_t M) {
    AneShareParams ap{};
    ap.M = M;
    ap.HID = sl.hidden_size;
    ap.INTER = sl.intermediate_size;
    ap.SUB = sl.sub_size;
    ap.DK = sl.dk_size;
    ap.n_subblocks = sl.n_subblocks;
    std::memcpy(ap.lin_base_w, sl.lin_base_w, sizeof(ap.lin_base_w));
    std::memcpy(ap.lin_chunk_w, sl.lin_chunk_w, sizeof(ap.lin_chunk_w));
    std::memcpy(ap.lin_hdr_w, sl.lin_hdr_w, sizeof(ap.lin_hdr_w));
    return ap;
}

inline uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

template <typename W>
static inline bool q4_is_aligned16(const W& w) {
    if (w.tile.buffer != nil) return true;
    return ((w.w.offset & 15u) == 0u) && ((w.s.offset & 1u) == 0u) && ((w.b.offset & 1u) == 0u) &&
           ((w.in_dim & 31u) == 0u);
}

template <typename W>
static inline bool q4_pair_aligned16(const W& a, const W& b) {
    return q4_is_aligned16(a) && q4_is_aligned16(b);
}

} // namespace mi
