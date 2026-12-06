// Kernel generator, attention layers: the fused q/k/v projection, the vocabulary head with per-threadgroup maxima and
// its second argmax pass, and the attention core of a verify round over an 8-bit paged KV cache (Q prep, KV prep, the
// attention pass on 8x8 simdgroup matrices, the split combine). See kgen.hpp for the conventions.
#pragma once

#include "kgen.hpp"

#include <cstdint>
#include <string>

namespace kgen {

// Shapes of an attention layer and the vocabulary head. The q projection carries the output gate: 2 * Hq * D rows;
// k and v have Hkv * D rows each; every projection reads hidden inputs.
struct AttnShapes {
    uint32_t hidden = 0, Hq = 0, Hkv = 0, D = 0, vocab = 0;
};

// ---- Projections and vocabulary head.
// Per-row argmax over the (value, index) maxima a gemm_q4 or gemv1 argmax epilogue wrote; N maxima per row at run time.
std::string argmax2(const std::string& name);

// The q, k and v projections of 8 rows in one kernel (gemm_q4, three segments), the vocabulary projection of 8 rows
// with per-threadgroup maxima (gemm_q4 argmax epilogue) and argmax2. Kernels, in order: g_fa_qkv<sfx>,
// g_lmhead_max_n<vocab>_k<hidden><sfx>, g_argmax2, where sfx is _a16 (aligned weight loads) or _u (byte-wise).
// Empty source when a shape constraint does not hold.
Library attn_library(const AttnShapes& s, bool aligned, std::string* why_not = nullptr);

// ---- Attention core, 8-bit paged KV. The kernel bodies assume head_dim 256 (32 lanes x 8 values per row, four
// simdgroups of 64 dims, 64-element quantization groups); the templates check D == 256. Values that feed float math
// (eps, rotary_dim, rope_theta, the score scale) are read at run time.
// Parameter structs, the KV slab tables, clamp_h2 and rope_regs. clamp_h2 is also in tiled_helpers(): use one of them.
std::string attn_structs();
// RMSNorm and NeoX RoPE of each query head, gate split out. tree: positions from TreeParams depths (buffer 6).
std::string attn_q_prep(const std::string& name, uint32_t D, bool tree);
// K RMSNorm and RoPE, then K and V quantized to 8 bits per 64-element group into the paged slabs (TreeParams: buffer 11).
std::string attn_kv_prep(const std::string& name, uint32_t D, bool tree);
// Attention pass for one KV head, a tile of 8 * NQ8 query rows (token x query head, GQA query heads per KV head) and one
// KV split: scores and P*V on 8x8 simdgroup matrices, online softmax in base 2, gated half output or split partials.
std::string attn_bq(const std::string& name, uint32_t D, uint32_t GQA, uint32_t NQ8);
// Combines up to 128 KV splits by their log-sum-exp and applies the output gate.
std::string attn_combine(const std::string& name, uint32_t D);

// The attention core library: prelude, attn_structs, Q prep and KV prep for sequential and tree positions, one
// attention pass with 8 * NQ8-row query tiles and the combine. Kernels, in order: g_fa_q_prep_seq, g_fa_q_prep_tree,
// g_fa_kv_prep_seq, g_fa_kv_prep_tree, g_fa_attn_bq<8 * NQ8>, g_fa_attn_combine. Uses s.D, s.Hq and s.Hkv.
// Empty source when a shape constraint does not hold.
Library attn_core_library(const AttnShapes& s, uint32_t NQ8 = 3, std::string* why_not = nullptr);

}  // namespace kgen
