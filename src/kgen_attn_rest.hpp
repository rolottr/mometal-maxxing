// Kernel generator: the full-attention kernels of prefill chunks (M > 8) and of 2..7-row verify passes.
//
// Configuration baked into every kernel here: 8-bit paged KV cache (KvSlabTableRO + phys_page_table), head_dim 256,
// FP32 Q [M, Hq, D], a sigmoid gate on the output, half output, no Quest pages, no window, no ring.
// Hq, Hkv and the GQA ratio are baked into indexing; M, positions, KV length, split count, eps, rotary_dim,
// rope_theta and the score scale stay run-time values (FullAttnParams / UnifiedAttnParams, mometal_abi.h layout), so
// the results match the hand-written kernels bit for bit under MTLMathModeSafe.
// Pure C++ (no Metal types). Uses prelude() and tiled_helpers() from kgen.hpp.
#pragma once

#include "kgen.hpp"

#include <cstdint>
#include <string>

namespace kgen {

// Structs (FullAttnParams, UnifiedAttnParams, KvSlabTableRO) and the inline helpers the kernels below share.
// Needs prelude() and tiled_helpers() (clamp_h2) before it.
std::string attn_rest_helpers();

// Q prep for the hierarchical prefill (qwen_full_attn_q_prep_unified, FC_QWEN_POS_MODE 0, FC_QWEN_Q_HIER true):
// RMSNorm, NeoX RoPE (rotary_dim % 64 == 0), gate split, Q written as half [Hq, M_pad, D] pre-scaled by scale*log2(e),
// rows M..M_pad-1 zeroed. Grid (Hq, M_pad), 32 threads.
std::string fa_q_prep_hier(const std::string& name, uint32_t Hq, uint32_t D, uint32_t rotary_dim);

// Two-level FlashAttention-2 prefill (qwen_gqa_prefill_flash_hier_unified, FC_QWEN_KV_BITS 8, FC_QWEN_KV_PAGED true).
// Grid (gqa, Hkv * M_pad / 64), 256 threads.
std::string fa_prefill_hier(const std::string& name, uint32_t Hq, uint32_t Hkv, uint32_t D);

// Attention pass 1 with 48 query rows per threadgroup (mometal_unified_attn_p1_2d_bq48, FC_KV_QUANT_MODE 1,
// use_page_table 2, mask_mode 0 or 1, window 0). Grid (ceil(Q_batch * gqa / 48), Hkv, splits), 384 threads.
std::string fa_attn_bq48(const std::string& name, uint32_t Hq, uint32_t Hkv, uint32_t D);

// Register-direct attention pass 1 with 8 * nq8 query rows per threadgroup (mometal_unified_attn_p1_reg4d,
// FC_REG4D_NQ8 nq8, FC_KV_QUANT_MODE 1, use_page_table 2, mask_mode 0 or 1, window 0).
// Grid (ceil(Q_batch * gqa / (8 * nq8)), Hkv, splits), 128 threads.
std::string fa_attn_rq(const std::string& name, uint32_t Hq, uint32_t Hkv, uint32_t D, uint32_t nq8);

// Kernel roles of attn_rest_library, in the order of Library::kernels.
enum AttnRestRole : int { AR_Q_PREP_HIER = 0, AR_PREFILL_HIER, AR_BQ48, AR_BQ16, AR_BQ24, AR_COUNT };
std::string attn_rest_name(int role, uint32_t Hq, uint32_t Hkv, uint32_t D);

// One library with every kernel above for a model's attention shape. Empty source (and *why_not) when the shape is
// outside the templates' constraints, so the engine keeps the hand-written path.
Library attn_rest_library(uint32_t Hq, uint32_t Hkv, uint32_t D, uint32_t rotary_dim, std::string* why_not = nullptr);

}  // namespace kgen
