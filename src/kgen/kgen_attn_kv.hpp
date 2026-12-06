// Kernel generator: full attention over a 16-bit or 4-bit KV cache (--kv-bits 16 and 4), paged (target layers) and
// flat (the MTP drafter's cache, which is 4-bit whenever head_dim is 256).
//
// Configuration baked into every kernel here: head_dim 256, the KV format (16: half rows of 512 bytes; 4: two values per
// byte, 128 bytes per row plus 4 half2 (scale, min), one per 64-element group), FP32 Q [M, Hq, D], a sigmoid gate on the
// output, half output, no Quest pages, no ring (UnifiedAttnParams.ring_capacity 0, mask_mode 0 or 1).
// Hq, Hkv and the GQA ratio are baked into indexing; M, positions, KV length, split count, window, sink, eps, rotary_dim,
// rope_theta and the score scale stay run-time values (FullAttnParams / UnifiedAttnParams, mometal_abi.h layout), so the
// results match the hand-written kernels bit for bit under MTLMathModeSafe.
// The paged hierarchical prefill, 48-row and register-direct passes are kgen_attn_rest's 8-bit templates with the KV
// loaders swapped (and 128 instead of 256 loader threads on full 48-row tiles, as the hand-written kernel does); the
// other passes and the KV prep are templates of their own.
// Pure C++ (no Metal types). Uses prelude(), tiled_helpers() and attn_rest_helpers().
#pragma once

#include "kgen.hpp"

#include <cstdint>
#include <string>

namespace kgen {

// KV loaders for one format (bits 16 or 4), the KvSlabTableRW and TreeParams structs and a window-aware mask test.
// Needs prelude(), tiled_helpers() and attn_rest_helpers() before it.
std::string attn_kv_helpers(uint32_t bits);

// K RMSNorm and NeoX RoPE (rotary_dim % 64 == 0), K and V stored as half (16) or quantized to 4 bits per 64-element
// group (4), into the paged slabs (KvSlabTableRW at 8, page table at 9) or the flat caches (4, 5; scales 6, 7).
// pos_mode (FC_QWEN_POS_MODE): 0 sequential, 1 M-RoPE positions [M, 3] (buffer 10), 2 TreeParams depths (buffer 11, rows
// >= 16 skipped), 3 WideTreeRoPEParams depths (buffer 12, rows >= 192 skipped). Grid (Hkv, M), 32 threads.
std::string kv_prep_kv(const std::string& name, uint32_t bits, uint32_t Hkv, uint32_t D, bool paged, uint32_t pos_mode);

// Attention pass 1 kernels that run every tile through the masked step (no interior fast path), with the sink + window
// rule, for mask_mode 0 or 1. Bindings as mometal_unified_attn_p1_*: Q 0, K 1, V 2, K scales 3, V scales 4 (flat; paged:
// KvSlabTableRO at 1, page table at 2), gate 5, out or partial out 6, partial LSE 7, UnifiedAttnParams 8, DAG masks 9.
// 8 rows when Q_batch * GQA <= 8, else 24, 4 simdgroups (one per D quarter), FP32 partial scores
// (mometal_unified_attn_p1). Grid (ceil(Q_batch * GQA / 24), Hkv, splits), 128 threads.
std::string attn_p1_kv(const std::string& name, uint32_t bits, uint32_t Hq, uint32_t Hkv, uint32_t D, bool paged);
// 24 rows, 3 Q groups x 2 D halves (mometal_unified_attn_p1_2d). Grid (ceil(Q_batch * GQA / 24), Hkv, splits), 192 threads.
std::string attn_2d_kv(const std::string& name, uint32_t bits, uint32_t Hq, uint32_t Hkv, uint32_t D, bool paged);
// 8 rows, one simdgroup per D quarter, flat cache (mometal_unified_attn_p1_m1_reg). Grid (ceil(Q_batch * GQA / 8), Hkv,
// splits), 128 threads.
std::string attn_m1_kv(const std::string& name, uint32_t bits, uint32_t Hq, uint32_t Hkv, uint32_t D);
// 48 rows, 3 Q groups x 4 D quarters, flat cache (mometal_unified_attn_p1_2d_bq48 without its paged fast path).
// Grid (ceil(Q_batch * GQA / 48), Hkv, splits), 384 threads.
std::string attn_bq48_flat_kv(const std::string& name, uint32_t bits, uint32_t Hq, uint32_t Hkv, uint32_t D);

// Kernel roles of attn_kv_library, in the order of Library::kernels when every role is requested.
enum AttnKvRole : int {
    AK_KV_PREP_SEQ = 0,    // qwen_full_attn_kv_prep_unified FC0 bits, FC1 0, FC2 true     grid (Hkv, M), 32
    AK_KV_PREP_MROPE,      //                                 FC0 bits, FC1 1, FC2 true     grid (Hkv, M), 32
    AK_KV_PREP_TREE,       //                                 FC0 bits, FC1 2, FC2 true     grid (Hkv, M), 32
    AK_KV_PREP_WIDE,       //                                 FC0 bits, FC1 3, FC2 true     grid (Hkv, M), 32
    AK_KV_PREP_FLAT_SEQ,   //                                 FC0 bits, FC1 0, FC2 false    grid (Hkv, M), 32
    AK_KV_PREP_FLAT_MROPE, //                                 FC0 bits, FC1 1, FC2 false    grid (Hkv, M), 32
    AK_KV_PREP_FLAT_TREE,  //                                 FC0 bits, FC1 2, FC2 false    grid (Hkv, M), 32
    AK_PREFILL_HIER,       // qwen_gqa_prefill_flash_hier_unified FC0 bits, FC2 true        grid (gqa, Hkv*M_pad/64), 256
    AK_BQ48,               // mometal_unified_attn_p1_2d_bq48, paged, mask 0/1, no window   grid (ceil(Qb*gqa/48), Hkv, S), 384
    AK_RQ8,                // mometal_unified_attn_p1_reg4d FC23 1, paged                   grid (ceil(Qb*gqa/8), Hkv, S), 128
    AK_RQ16,               //                                FC23 2                         grid (ceil(Qb*gqa/16), Hkv, S), 128
    AK_RQ24,               //                                FC23 3                         grid (ceil(Qb*gqa/24), Hkv, S), 128
    AK_2D,                 // mometal_unified_attn_p1_2d, paged, mask 0/1                   grid (ceil(Qb*gqa/24), Hkv, S), 192
    AK_P1,                 // mometal_unified_attn_p1, paged, mask 0/1                      grid (ceil(Qb*gqa/24), Hkv, S), 128
    AK_FLAT_M1,            // mometal_unified_attn_p1_m1_reg, flat, mask 0/1, window        grid (ceil(Qb*gqa/8), Hkv, S), 128
    AK_FLAT_2D,            // mometal_unified_attn_p1_2d, flat, mask 0/1, window            grid (ceil(Qb*gqa/24), Hkv, S), 192
    AK_FLAT_BQ48,          // mometal_unified_attn_p1_2d_bq48, flat, mask 0/1, window       grid (ceil(Qb*gqa/48), Hkv, S), 384
    AK_FLAT_P1,            // mometal_unified_attn_p1, flat, mask 0/1, window               grid (ceil(Qb*gqa/24), Hkv, S), 128
    AK_COUNT
};
constexpr uint32_t AK_ALL = (1u << AK_COUNT) - 1u;
constexpr uint32_t AK_PAGED = (1u << AK_KV_PREP_SEQ) | (1u << AK_KV_PREP_MROPE) | (1u << AK_KV_PREP_TREE) | (1u << AK_KV_PREP_WIDE) |
                              (1u << AK_PREFILL_HIER) | (1u << AK_BQ48) | (1u << AK_RQ8) | (1u << AK_RQ16) | (1u << AK_RQ24) |
                              (1u << AK_2D) | (1u << AK_P1);
constexpr uint32_t AK_FLAT = AK_ALL & ~AK_PAGED;
std::string attn_kv_name(int role, uint32_t bits, uint32_t Hq, uint32_t Hkv, uint32_t D);
bool attn_kv_supported(uint32_t bits, uint32_t Hq, uint32_t Hkv, uint32_t D, uint32_t rotary_dim, std::string* why_not = nullptr);

// One library with the requested roles (bit mask of AttnKvRole) for one KV format. Empty source (and *why_not) when the
// shape or format is outside the templates' constraints, so the engine keeps the hand-written path.
Library attn_kv_library(uint32_t bits, uint32_t Hq, uint32_t Hkv, uint32_t D, uint32_t rotary_dim, uint32_t roles = AK_ALL,
                        std::string* why_not = nullptr);

}  // namespace kgen
