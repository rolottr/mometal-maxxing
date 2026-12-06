// Kernel generator templates for the DFlash 2 drafter (the hand-written kernels are in shaders/dflash.metal).
//
// Same conventions as kgen.hpp: hidden size, head counts, head dimension, conv group size, ring window, split-K
// factor and selector rank are baked into indexing and loop bounds; row counts, positions, eps, rope_theta and every
// divisor that feeds float math stay run-time values read from the engine's own parameter structs, which the
// generated kernels take at the same buffer index as the hand-written ones. Each generated kernel uses the grid,
// threadgroup size and bindings of the kernel it replaces, so the engine only swaps the pipeline.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "kgen.hpp"

namespace kgen {

// The drafter's parameter structs (layouts of src/models/qwen38/qwen38.mm and src/models/dflash.mm) and its shared helpers.
std::string dflash_helpers();

// ---- Norms and reducers (replace dflash_rmsnorm_f16, dflash_rmsnorm_apply_f16, dflash_sk_reduce_sq_p1,
//      dflash_sk_reduce_conv_fin_add_p1, dflash_sk_reduce_rmsnorm_f16).
std::string df_rmsnorm(const std::string& name, uint32_t D);
std::string df_rms_apply(const std::string& name, uint32_t D);
std::string df_sk_sq(const std::string& name, uint32_t D, uint32_t SK);
std::string df_sk_conv_add(const std::string& name, uint32_t D, uint32_t gs, uint32_t SK);
std::string df_sk_rmsnorm(const std::string& name, uint32_t D, uint32_t SK);

// ---- GroupedDynamicCausalConv without a fused projection (replace dflash_conv_prepare_f16,
//      dflash_conv_finish_add_rmsnorm_f16, dflash_sk_reduce_conv_fin_norm_f16). SK = 0: the conv input is one
//      float buffer instead of split-K partials.
std::string df_conv_prep(const std::string& name, uint32_t D, uint32_t gs);
std::string df_conv_fin_norm(const std::string& name, uint32_t D, uint32_t gs, uint32_t SK);

// ---- Attention inputs (replace dflash_qkv_prep and dflash_context_kv_write): per-head RMSNorm and RoPE.
std::string df_qkv_prep(const std::string& name, uint32_t Hq, uint32_t Hkv, uint32_t Dh);
std::string df_kv_write(const std::string& name, uint32_t Hkv, uint32_t Dh, uint32_t window);

// ---- Target hidden capture and selector projection (replace dflash_capture_hidden, dflash_hidden_proj_f16).
std::string df_capture(const std::string& name, uint32_t D, uint32_t n_targets);
std::string df_hidden_proj(const std::string& name, uint32_t R, uint32_t D);

// ---- Top-K merge (replaces dflash_lmhead_topk16_p2 for K = top_k).
std::string df_topk_p2(const std::string& name, uint32_t K);

// ---- Q4 GEMMs fused with drafter epilogues, aligned (8-byte W) or byte-wise weight loads
//      (replace dflash_kernel_proj_conv_prep_f16, dflash_qkv_fused_q4_f16x, dflash_o_proj_conv_fin_add_f16x,
//      dflash_lmhead_q4_topk16_p1).
std::string df_kp_conv_prep(const std::string& name, uint32_t D, uint32_t gs, bool aligned);
std::string df_qkv_fused(const std::string& name, uint32_t Nq, uint32_t Nk, uint32_t Nv, uint32_t K, bool aligned);
std::string df_oproj_conv_add(const std::string& name, uint32_t D, uint32_t K, uint32_t gs, bool aligned);
std::string df_lmhead_topk_p1(const std::string& name, uint32_t K, uint32_t top_k, bool aligned);

// ---- Library for one drafter.
struct DflashShapes {
    uint32_t H = 0;          // hidden_size
    uint32_t I = 0;          // intermediate_size (down_proj in_dim, picks the split-K factor)
    uint32_t Hq = 0, Hkv = 0, Dh = 0;
    uint32_t gs = 0;         // conv_group_size
    uint32_t window = 0;     // sliding_window
    uint32_t n_targets = 0;  // target_layer_ids.size(); fc in_dim = n_targets * H
    uint32_t R = 0;          // selector_rank
    uint32_t top_k = 32;     // df_sel_top_k_
    bool is_causal = false;  // causal mask within the draft block (Qwen4 DFlash2)
};

// One kernel per role. _A16 roles need 8-byte aligned W and 2-byte aligned S and B; _U roles load bytes.
enum DflashRole : int {
    DF_RMSNORM = 0,       // dflash_rmsnorm_f16
    DF_RMS_APPLY,         // dflash_rmsnorm_apply_f16
    DF_SK_SQ_FC,          // dflash_sk_reduce_sq_p1, fc split-K factor for 2..8 rows
    DF_SK_SQ_2,           // dflash_sk_reduce_sq_p1, sk = 2 (1 row)
    DF_SK_CONV_ADD,       // dflash_sk_reduce_conv_fin_add_p1, down_proj split-K factor
    DF_SK_RMSNORM_FC,     // dflash_sk_reduce_rmsnorm_f16, fc split-K factor
    DF_SK_RMSNORM_2,      // dflash_sk_reduce_rmsnorm_f16, sk = 2
    DF_CONV_PREP,         // dflash_conv_prepare_f16
    DF_CONV_FIN_NORM,     // dflash_conv_finish_add_rmsnorm_f16
    DF_SK_CONV_FIN_NORM,  // dflash_sk_reduce_conv_fin_norm_f16, down_proj split-K factor
    DF_QKV_PREP,          // dflash_qkv_prep
    DF_KV_WRITE,          // dflash_context_kv_write
    DF_CAPTURE,           // dflash_capture_hidden
    DF_HIDDEN_PROJ,       // dflash_hidden_proj_f16
    DF_TOPK_P2,           // dflash_lmhead_topk16_p2
    DF_KP_CONV_A16, DF_KP_CONV_U,   // dflash_kernel_proj_conv_prep_f16
    DF_QKV_A16, DF_QKV_U,           // dflash_qkv_fused_q4_f16x, Q, K and V (draft step)
    DF_KV_A16, DF_KV_U,             // dflash_qkv_fused_q4_f16x, K and V only (context commit)
    DF_OPROJ_A16, DF_OPROJ_U,       // dflash_o_proj_conv_fin_add_f16x
    DF_LMH_TOPK_A16, DF_LMH_TOPK_U, // dflash_lmhead_q4_topk16_p1
    DF_COUNT
};
// Split-K factors the engine picks (src/models/qwen38/qwen38.mm): fc over 2..8 rows and down_proj.
uint32_t df_fc_sk(const DflashShapes& s);
uint32_t df_down_sk(const DflashShapes& s);
std::string df_name(int role, const DflashShapes& s);
bool dflash_supported(const DflashShapes& s, std::string* why_not = nullptr);
// prelude + dflash_helpers + one kernel per role; empty source when a shape constraint does not hold.
Library dflash_library(const DflashShapes& s, std::string* why_not = nullptr);

}  // namespace kgen
