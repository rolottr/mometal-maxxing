// Kernel generator, 1-row decode: every kernel of a one-token decode step outside the MLP, for the recurrent (Gated
// DeltaNet) layers, the attention layers and the vocabulary head. Assembled from the templates of kgen.hpp,
// kgen_gdn.hpp and kgen_attn.hpp; same conventions (shapes baked into indexing and loop bounds, values that feed float
// math read at run time).
#pragma once

#include "kgen.hpp"
#include "kgen_attn.hpp"
#include "kgen_gdn.hpp"

#include <string>

namespace kgen {

// Prelude, GEMV helpers, the recurrent structs, the attention structs (their TreeParams renamed TreeParams_att, as the
// recurrent structs already define TreeParams) and these kernels, in order (H = hidden, C = g.C(), Z = Hv * Dv,
// NQ = 2 * Hq * D, NKV = Hkv * D):
//   g_d1_store_n<N> for N = C, Z, NQ, NKV   1-row GEMV over H inputs (a name two projections share appears once)
//   g_d1_ab                                  a and b projections, Hv outputs each, 8-row GEMM with row guards
//                                            (QmmParams at buffer 9) and byte-wise weight loads
//   g_d1_part_n<H>_k<Z>_sk2                  output projection of the recurrent layer, two split-K partials
//   g_d1_reduce_norm_n<H>_sk2                residual add of the partials and RMSNorm
//   g_d1_lmhead_max, g_d1_argmax2            vocabulary GEMV with per-threadgroup maxima, then the argmax
//   g_d1_prework, g_d1_recurrence, g_d1_gnorm    decode prework, recurrence, gated RMSNorm
//   g_d1_attn_bq8                            attention pass with 8-row query tiles
// Library::kernels lists the names in source order. The source is byte-identical to what gen_d1.py writes for the
// same shapes. Empty source when a shape constraint does not hold (reason in *why_not).
Library d1_library(const GdnShape& g, const AttnShapes& a, std::string* why_not = nullptr);

}  // namespace kgen
