// Kernel generator: attention kernels of the features outside the default path.
//
//   - Quest block-sparse KV (--sparse-kv-budget): the page bounds, the page scores and the top-K page selection
//     (one query block, or one per block of 8 query rows), and the attention passes over the selected pages of the
//     8-bit paged KV cache (UnifiedAttnParams.use_page_table 3 with UATTN_FLAG_PAGE_COUNTS).
//   - M-RoPE positions of image prompts (FC_QWEN_POS_MODE 1): Q prep (FP32 and hierarchical FP16) and KV prep (8-bit
//     paged, and 4-bit flat for the MTP head).
//   - The MTP head's attention: KV prep into its flat 4-bit KV cache (sequential, M-RoPE and tree positions) and the
//     attention passes over that cache that encode_unified_attn picks, in its order: Q_batch * GQA above 24 (48-row
//     tile), Q_batch 1 (8-row tiles), Q_batch * GQA in 9..24 (24-row tile), else the generic pass (Q_batch >= 2 with
//     Q_batch * GQA <= 8, so GQA <= 4); the MTP's sliding window (window_size, sink_tokens) stays a run-time value.
//
// Baked into every kernel: head_dim 256, Hq, Hkv and the GQA ratio, a sigmoid output gate, half output, FP32 Q
// [M, Hq, D]. Row counts, positions, KV length, split counts, page lists, eps, rotary_dim, rope_theta, the score scale
// and the window stay run-time values (FullAttnParams / UnifiedAttnParams / QuestParams, mometal_abi.h layout), and
// every sum is taken in the hand-written kernel's order, so the results match it bit for bit under MTLMathModeSafe.
// Pure C++ (no Metal types). Uses prelude(), tiled_helpers() (kgen.hpp), attn_rest_helpers() (kgen_attn_rest.hpp) and
// attn_combine() (kgen_attn.hpp).
#pragma once

#include "kgen.hpp"

#include <cstdint>
#include <string>

namespace kgen {

struct AttnFeatShape {
    uint32_t Hq = 0, Hkv = 0, D = 0, rotary_dim = 0;
};

// QuestParams, TreeParams, KvSlabTableRW, the M-RoPE rotation, the windowed visibility test and the 16-token KV tile
// loaders (4-bit flat, 8-bit paged). Needs prelude(), tiled_helpers() and attn_rest_helpers() before it.
std::string attn_feat_helpers(const AttnFeatShape& s);

// ---- M-RoPE and MTP KV prep.
// Q prep with M-RoPE positions (pos3d [M, 3] at buffer 5): FP32 Q [M, Hq, D] (hier false, as attn_q_prep) or FP16 Q
// [Hq, M_pad, D] pre-scaled by scale * log2(e) (hier true, as fa_q_prep_hier). Grid (Hq, M or M_pad), 32 threads.
std::string af_q_prep_mrope(const std::string& name, const AttnFeatShape& s, bool hier);
// K RMSNorm and RoPE, then K and V quantized per 64-element group: 8-bit into the paged slabs (paged) or 4-bit into a
// flat cache [pos, Hkv, D / 2] with scales [pos, Hkv, 4] (flat). pos_mode 0 sequential, 1 M-RoPE (buffer 10),
// 2 tree depths (TreeParams at buffer 11). Grid (Hkv, M), 32 threads.
std::string af_kv_prep(const std::string& name, const AttnFeatShape& s, uint32_t bits, bool paged, uint32_t pos_mode);

// ---- Attention passes. Which KV source a pass reads:
enum AfKv : int {
    AF_KV_FLAT4 = 0,   // flat 4-bit cache (the MTP head), causal or tree mask with the sliding window at run time
    AF_KV_QUEST8,      // 8-bit paged slabs over the Quest page list (one slot per KV head, or per block of 8 query rows)
};
// 8 query rows, 4 simdgroups of 64 dims (mometal_unified_attn_p1_m1_reg). Grid (ceil(Q_batch * gqa / 8), Hkv, splits),
// 128 threads.
std::string af_attn_m1(const std::string& name, const AttnFeatShape& s, AfKv kv);
// 24 query rows, 3 query groups x 2 dim halves (mometal_unified_attn_p1_2d). Grid (ceil(Q_batch * gqa / 24), Hkv,
// splits), 192 threads.
std::string af_attn_2d(const std::string& name, const AttnFeatShape& s, AfKv kv);
// 48 query rows, 3 query groups x 4 dim quarters, FP16 P @ V flushed into FP32 every 512 tokens
// (mometal_unified_attn_p1_2d_bq48). Grid (ceil(Q_batch * gqa / 48), Hkv, splits), 384 threads.
std::string af_attn_bq48(const std::string& name, const AttnFeatShape& s, AfKv kv);
// The generic pass (mometal_unified_attn_p1 at head_dim 256): tiles of 8 query rows when Q_batch * gqa <= 8, else of
// 24, chosen at run time as the hand kernel does; 4 simdgroups of 64 dims, FP32 scores. Grid (ceil(Q_batch * gqa / 24),
// Hkv, splits), 128 threads (the engine sizes the grid with 24-row tiles for this pass).
std::string af_attn_p1(const std::string& name, const AttnFeatShape& s, AfKv kv);
// Register-direct pass over the Quest pages, 8 * nq8 query rows (mometal_unified_attn_p1_reg4d, FC_REG4D_NQ8 nq8,
// use_page_table 3). Grid (ceil(Q_batch * gqa / (8 * nq8)), Hkv, splits), 128 threads.
std::string af_attn_quest_rq(const std::string& name, const AttnFeatShape& s, uint32_t nq8);

// ---- Quest page selection (32-token pages, head_dim 256, up to 6 query heads per KV head).
// Per-dimension (min, max) of K over each page [start_page, end_page) of the 8-bit paged cache, as half2.
// Grid (Hkv, end_page - start_page), 256 threads.
std::string af_quest_bounds(const std::string& name, const AttnFeatShape& s);
// Upper-bound score of every middle page per query head; mb8: one slot per block of 8 query rows, 2 blocks per pass.
// Grid (Hkv, 16, mb8 ? ceil(ceil(M / 8) / 4) : 1), 256 threads.
std::string af_quest_score(const std::string& name, const AttnFeatShape& s, bool mb8);
// Radix top-K of the middle pages plus the sink and recent pages, as an ascending page list and a count per slot.
// Grid (Hkv, mb8 ? ceil(M / 8) : 1), 256 threads. As in the hand kernel, places left at an exactly tied cutoff key are
// filled through an atomic counter, so which of the tied pages are kept can differ from run to run.
std::string af_quest_topk(const std::string& name, const AttnFeatShape& s, bool mb8);

// Kernel roles of attn_feat_library.
enum AttnFeatRole : int {
    AF_Q_PREP_MROPE = 0,   // qwen_full_attn_q_prep_unified        FC1=1 FC3=false
    AF_Q_PREP_HIER_MROPE,  // qwen_full_attn_q_prep_unified        FC1=1 FC3=true
    AF_KV_PREP_MROPE,      // qwen_full_attn_kv_prep_unified       FC0=8 FC1=1 FC2=true
    AF_MTP_KV_PREP_SEQ,    // qwen_full_attn_kv_prep_unified       FC0=4 FC1=0 FC2=false
    AF_MTP_KV_PREP_MROPE,  // qwen_full_attn_kv_prep_unified       FC0=4 FC1=1 FC2=false
    AF_MTP_KV_PREP_TREE,   // qwen_full_attn_kv_prep_unified       FC0=4 FC1=2 FC2=false
    AF_MTP_ATTN_M1,        // mometal_unified_attn_p1_m1_reg       FC22=2, flat
    AF_MTP_ATTN_2D,        // mometal_unified_attn_p1_2d           FC22=2, flat
    AF_MTP_ATTN_BQ48,      // mometal_unified_attn_p1_2d_bq48      FC22=2, flat
    AF_MTP_ATTN_P1,        // mometal_unified_attn_p1              FC22=2, flat
    AF_QUEST_BOUNDS,       // qwen_quest_build_bounds_unified      FC0=8 FC2=true
    AF_QUEST_SCORE,        // qwen_quest_score_pages_unified       FC10=false
    AF_QUEST_SCORE_MB8,    // qwen_quest_score_pages_unified       FC10=true
    AF_QUEST_TOPK,         // qwen_quest_select_topk_unified       FC10=false
    AF_QUEST_TOPK_MB8,     // qwen_quest_select_topk_unified       FC10=true
    AF_QUEST_RQ8,          // mometal_unified_attn_p1_reg4d        FC22=1 FC23=1, use_page_table 3
    AF_QUEST_RQ16,         //                                      FC23=2
    AF_QUEST_RQ24,         //                                      FC23=3
    AF_QUEST_2D,           // mometal_unified_attn_p1_2d           FC22=1, use_page_table 3
    AF_QUEST_BQ48,         // mometal_unified_attn_p1_2d_bq48      FC22=1, use_page_table 3
    AF_QUEST_P1,           // mometal_unified_attn_p1              FC22=1, use_page_table 3
    AF_COMBINE,            // mometal_unified_attn_combine_p2      FC20=256 (attn_combine, for the passes above)
    AF_COUNT
};
constexpr uint32_t AF_ALL = (1u << AF_COUNT) - 1u;
// Role groups, for building only what a run needs.
constexpr uint32_t AF_MROPE = (1u << AF_Q_PREP_MROPE) | (1u << AF_Q_PREP_HIER_MROPE) | (1u << AF_KV_PREP_MROPE);
constexpr uint32_t AF_MTP = (1u << AF_MTP_KV_PREP_SEQ) | (1u << AF_MTP_KV_PREP_MROPE) | (1u << AF_MTP_KV_PREP_TREE) |
                            (1u << AF_MTP_ATTN_M1) | (1u << AF_MTP_ATTN_2D) | (1u << AF_MTP_ATTN_BQ48) | (1u << AF_MTP_ATTN_P1) |
                            (1u << AF_COMBINE);
constexpr uint32_t AF_QUEST = (1u << AF_QUEST_BOUNDS) | (1u << AF_QUEST_SCORE) | (1u << AF_QUEST_SCORE_MB8) |
                              (1u << AF_QUEST_TOPK) | (1u << AF_QUEST_TOPK_MB8) | (1u << AF_QUEST_RQ8) | (1u << AF_QUEST_RQ16) |
                              (1u << AF_QUEST_RQ24) | (1u << AF_QUEST_2D) | (1u << AF_QUEST_BQ48) | (1u << AF_QUEST_P1) |
                              (1u << AF_COMBINE);
// The roles that apply RoPE (Q and KV prep): only these constrain rotary_dim.
constexpr uint32_t AF_ROPE = AF_MROPE | (1u << AF_MTP_KV_PREP_SEQ) | (1u << AF_MTP_KV_PREP_MROPE) | (1u << AF_MTP_KV_PREP_TREE);

std::string attn_feat_name(int role, const AttnFeatShape& s);
// Whether the templates of `roles` take this shape: head_dim 256 and Hq a multiple of Hkv for every role; rotary_dim a
// multiple of 64 and at most head_dim only when `roles` includes a role of AF_ROPE. rotary_dim is a constraint, not a
// baked value: every kernel reads it from FullAttnParams.
bool attn_feat_supported(const AttnFeatShape& s, std::string* why_not = nullptr, uint32_t roles = AF_ALL);

// One library with the kernels of the roles in the bit mask `roles`, in role order (Library::kernels lists only those;
// look a kernel up by attn_feat_name). Empty source (and *why_not) when attn_feat_supported(s, why_not, roles) fails,
// so the engine keeps the hand-written kernels.
Library attn_feat_library(const AttnFeatShape& s, uint32_t roles = AF_ALL, std::string* why_not = nullptr);

}  // namespace kgen
