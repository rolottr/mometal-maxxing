// Kernel generator templates for the DFlash 2 drafter kernels kgen_dflash.hpp leaves out: the draft step's attention
// (pass 1 over the sliding-window ring plus the block rows, and the split combine), the candidate selector, and the
// lm_head + top-K pass 1 pair of encode_lmhead_topk_fast.
//
// Same conventions as kgen_dflash.hpp: head counts, head dimension, GQA ratio, ring window, hidden size, selector rank
// and top-K count are baked into indexing and loop bounds; row counts, positions, KV length, ring start, split count,
// the score scale, vocabulary bounds and sampling settings stay run-time values read from the engine's own parameter
// structs (UnifiedAttnParams, DFlashLmHeadQ4Params, DFlashTopKIndexedParams, DFlashSelectorParams) at the buffer index
// of the hand-written kernel. Each generated kernel takes the grid, threadgroup size and bindings of the kernel it
// replaces and sums in its order, so its outputs are bitwise-equal under MTLMathModeSafe and the engine only swaps the
// pipeline.
#pragma once

#include <cstdint>
#include <string>

#include "kgen.hpp"
#include "kgen_dflash.hpp"

namespace kgen {

// The parameter structs and helpers the kernels below add to dflash_helpers() (UnifiedAttnParams, DFlashLmHeadQ4Params,
// DFlashTopKIndexedParams, DFlashDraftDist, DFlashSelectorParams, a BF16 pair loader, the SplitMix64 draw and the
// 16-lane bitonic sort). Needs prelude() and dflash_helpers() before it.
std::string dflash_rest_helpers();

// ---- Draft-step attention (replace mometal_unified_attn_p1 with FC_HEAD_DIM = Dh, FC_GQA_RATIO = Hq / Hkv,
//      FC_KV_QUANT_MODE = 0, and mometal_unified_attn_combine_p2 with FC_HEAD_DIM = Dh), specialized on the drafter's
//      dispatch: mask_mode 2 (bidirectional over FP16 ring slots [Hkv, window, Dh] plus the block rows K_extra/V_extra
//      [Hkv, Q_batch, Dh]), Q half [Hq, 8, Dh], half output, no gate, no paging.
std::string df_attn_p1(const std::string& name, uint32_t Hq, uint32_t Hkv, uint32_t Dh, uint32_t window, bool is_causal = false);
std::string df_attn_combine(const std::string& name, uint32_t Hq, uint32_t Dh);

// ---- lm_head over V_eff rows (direct or through a row map) into FP32 logits [M, V_eff], then a per-2048-column
//      top-K (replace dflash_lmhead_q4_f16x and dflash_lmhead_topk16_p1_indexed for K = top_k). Aligned (8-byte W,
//      2-byte S and B) or byte-wise weight loads.
std::string df_lmhead_q4(const std::string& name, uint32_t K, bool aligned);
std::string df_topk_p1_indexed(const std::string& name, uint32_t top_k);

// ---- Candidate selector over the P rows' top-K candidates, greedy or sampled (replaces dflash_candidate_select for
//      K = top_k <= 32 candidates per row and selector rank R).
std::string df_cand_select(const std::string& name, uint32_t R, uint32_t K);

enum DflashRestRole : int {
    DFR_ATTN_P1 = 0,      // mometal_unified_attn_p1 (FC20 = Dh, FC21 = Hq / Hkv, FC22 = 0), mask_mode 2
    DFR_ATTN_P2,          // mometal_unified_attn_combine_p2 (FC20 = Dh)
    DFR_LMHEAD_A16,       // dflash_lmhead_q4_f16x, aligned weights
    DFR_LMHEAD_U,         // dflash_lmhead_q4_f16x, byte-wise weights
    DFR_TOPK_P1_IDX,      // dflash_lmhead_topk16_p1_indexed
    DFR_CAND_SELECT,      // dflash_candidate_select
    DFR_COUNT
};
std::string df_rest_name(int role, const DflashShapes& s);
bool dflash_rest_supported(const DflashShapes& s, std::string* why_not = nullptr);
// prelude + dflash_helpers + dflash_rest_helpers + one kernel per role (kernels[i] = df_rest_name(i, s)); empty source
// when a shape constraint does not hold.
Library dflash_rest_library(const DflashShapes& s, std::string* why_not = nullptr);

}  // namespace kgen
