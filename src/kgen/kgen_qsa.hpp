// Kernel generator: the QSA indexer and the sparse attention of Qwen4's attention layers (mlx-lm qwen4_exp QSAIndexer,
// Attention._sparse_attention). See kgen.hpp for the conventions.
//
// The indexer keeps, per attention layer, one key per complete block of `compress` tokens: the mean of the block's raw
// indexer keys, RMSNorm (k_layernorm) and RoPE at the block's first position, float32 [blocks, ID]. The raw keys of the
// last tokens live in a ring of float32 rows, so a block that spans two chunks (or a rolled-back verify round) still
// finds them. Each query scores the complete blocks before it by the sum over the IH indexer heads of relu(q . k) /
// sqrt(ID), keeps the top `topk`, and attends to those blocks plus its own partial block (the positions of its block up
// to itself). The kernels here:
//   qsa_prep    q RMSNorm (q_layernorm) and RoPE per indexer head; the raw key into the ring; the key of each block that
//               the chunk completes                                                            grid (IH + 1, M), 32
//   qsa_score   float32 scores [M, stride] on 8x8 float simdgroup matrices                     grid (ceil(nb / 32), ceil(M / TQ)), 128
//   qsa_topk    per row, the top `topk` block ids in ascending order (radix select on the float bits, ties to the lower
//               id) and the own partial block; a row with at most `topk` complete blocks takes all of them  grid (M), 1024
//               Few rows over many blocks split it in two stages: the top `topk` of each slice of the row (grid
//               (slices, M)), then the top `topk` of those candidates (grid (M)); the result is the same list.
//   qsa_attn    attention of each token over its listed blocks: the GQA query heads of one KV head as the 8 rows of the
//               simdgroup matrices, 16 keys (4 blocks) per step, FP32 scores and P V accumulators, online softmax in
//               base 2, gated half output or split partials for attn_combine            grid (M, Hkv, splits), 128
// Shapes baked in: IH, ID (128), compress (4), the attention's Hq, Hkv and head_dim (256, 16-bit flat KV cache rows
// [token, Hkv, 256]). Pure C++ (no Metal types).
#pragma once

#include "kgen.hpp"

#include <cstdint>
#include <string>

namespace kgen {

struct QsaShape {
    uint32_t IH = 4, ID = 128, compress = 4;   // indexer_n_heads, indexer_head_dim, indexer_compress_ratio
    uint32_t Hq = 16, Hkv = 2, D = 256;        // the attention's heads and head_dim
    uint32_t kv_bits = 16;                     // 16 (FP16), 8 (Q8_G64), or 4 (Q4_G64)
    bool paged = false;                        // paged RadixKvPool slabs (Q4KvSlabTable) + phys_pt
    bool bkeys_f16 = false;                    // store QSA queries and block keys in FP16
};
bool qsa_supported(const QsaShape& s, std::string* why_not = nullptr);

// struct QsaParams (the C++ side must match it).
std::string qsa_structs();
std::string qsa_prep(const std::string& name, const QsaShape& s);
// TQ tokens per threadgroup: 2 (one 8-row fragment, decode) or 8 (four fragments, prefill).
std::string qsa_score(const std::string& name, const QsaShape& s, uint32_t TQ);
enum class TopkStage { Whole, Part, Merge };
std::string qsa_topk(const std::string& name, const QsaShape& s, TopkStage stage);
std::string qsa_attn(const std::string& name, const QsaShape& s, uint32_t BK = 16);

// prelude, attn_structs, qsa_structs and the kernels, in this order: qsa_prep, qsa_score (TQ 2), qsa_score (TQ 8),
// qsa_topk (whole), qsa_attn (BK 16), qsa_topk (part), qsa_topk (merge), qsa_attn (BK 32). Empty source when a shape
// constraint does not hold.
Library qsa_library(const QsaShape& s, std::string* why_not = nullptr);

}  // namespace kgen
