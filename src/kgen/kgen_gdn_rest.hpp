// Kernel generator, recurrent (Gated DeltaNet) layer: the prefill kernels (M > 8) and the Tree-WY commit kernels of
// the verify rounds. The decode prework / recurrence / gated norm and the 8-row Tree-WY verify have their own templates.
//
// Every template bakes the layer's shapes (heads, head dims, conv width, chunk sizes) into indexing and loop bounds.
// Values that feed float math (1/sqrt(Dk), eps, the norm lengths) and the row counts stay run-time parameters, and
// every sum is taken in the order of the hand-written kernel it replaces, so the results match it bit for bit.
// The parameter structs have the layouts of the engine's GdnPrepParams, GdnConvParams, GdnRecParams, GdnNormParams,
// GdnWyParams, GdnTreeWyCommitParams and PathReplayParams (names end in Rt here, as NormRt does in prelude()).
#pragma once

#include "kgen.hpp"

#include <cstdint>
#include <string>

namespace kgen {

struct GdnRestShape {
    uint32_t Hk = 0, Hv = 0;   // key/query heads, value heads
    uint32_t Dk = 0, Dv = 0;   // key and value head dims
    uint32_t KC = 4;           // conv kernel width (the conv state holds KC - 1 rows)
    uint32_t C() const { return 2 * Hk * Dk + Hv * Dv; }
};

// Parameter structs and the stochastic-rounding BF16 helpers. Needs prelude() before it.
std::string gdn_rest_helpers();

// ---- prefill (M > 8): conv1d + SiLU, Q/K RMSNorm, gates; then the conv state; then the recurrence; then the norm.
// conv1d + SiLU with Q/K RMSNorm and the gates, 8 rows per threadgroup; outputs FP16 (f16) or FP32. The conv state is
// read, not written. Replaces qwen_gdn_prework_unified with FC_QWEN_GDN_PREFILL (pf_f16 / pf_f32).
std::string gdn_prework_prefill(const std::string& name, const GdnRestShape& s, bool f16);
// The conv state after M rows (in place). Replaces qwen_gdn_conv_state_update.
std::string gdn_conv_update(const std::string& name, const GdnRestShape& s);
// The token-by-token recurrence, 4 value rows per simdgroup, BF16 state committed by stochastic rounding; FP16 or FP32
// q/k/v/y. Replaces qwen_gdn_recurrence_unified (f16 / f32). state_f32: the state buffers (5 and 8) hold FP32
// [Hv, Dv, Dk] and are read and written as is (no rounding); the default is the BF16 form above.
std::string gdn_recurrence(const std::string& name, const GdnRestShape& s, bool f16, bool state_f32 = false);
// out = RMSNorm(y) * w * act(z) as FP16, y in FP16 (f16_in) or FP32, act SiLU ("silu", Qwen3.8) or the logistic sigmoid
// ("sigmoid", Qwen4's output_gate_type). Replaces qwen_gdn_rmsnorm_gated_f16_unified (silu).
std::string gdn_gated_norm(const std::string& name, const GdnRestShape& s, bool f16_in, const std::string& gate = "silu");
// Chunkwise extended-WY prefill, 64-token chunks: the factors of each chunk, then the recurrence over chunks.
// Replace qwen_gdn_wy_chunk_factor and qwen_gdn_wy_chunk_recurrence. f32: q and k FP32 [M, Hk, Dk], v the FP32 conv
// output [M, C] (bound at its V channels, row stride C), every product in FP32, y FP32 [M, Hv, Dv], and the state FP32
// [Hv, Dv, Dk] read and written as is (no rounding); the default is FP16 q, k, v and y with the BF16 state.
std::string gdn_wy_factor(const std::string& name, const GdnRestShape& s, bool f32 = false);
std::string gdn_wy_recurrence(const std::string& name, const GdnRestShape& s, bool f32 = false);

// ---- after a Tree-WY verify round (1..8 rows): the rank-L state commit along the winning path, and the conv state
// shifted along the same path. Replace qwen_gdn_tree_wy_commit and qwen_gdn_prework_replay_unified (narrow) when it
// runs with GDN_REPLAY_FLAG_CONV_STATE_ONLY.
std::string gdn_tree_wy_commit(const std::string& name, const GdnRestShape& s);
std::string gdn_replay_conv(const std::string& name, const GdnRestShape& s);

enum GdnRestRole : int {
    GR_PREWORK_F16 = 0, GR_PREWORK_F32, GR_CONV_UPDATE, GR_REC_F16, GR_REC_F32, GR_NORM_F16, GR_NORM_F32,
    GR_WY_FACTOR, GR_WY_REC, GR_COMMIT, GR_REPLAY_CONV, GR_COUNT
};
std::string gdn_rest_name(int role, const GdnRestShape& s);
bool gdn_rest_supported(const GdnRestShape& s, std::string* why_not = nullptr);

// Every kernel above for one layer shape, kernels[i] = gdn_rest_name(i, s). With with_prelude, the source starts with
// prelude(); without it the caller puts prelude() in front (for one library with the other generated kernels).
// Empty source when the shape is unsupported.
Library gdn_rest_library(const GdnRestShape& s, bool with_prelude = true, std::string* why_not = nullptr);

}  // namespace kgen
