// Kernel generator, Qwen4 per-layer n-gram embedding (layers.py PLELayer): the key and value projections of the
// gathered n-gram rows (Q4 g64; 1 row, 2..4 rows and 64-row tiles, from kgen.cpp's gemv1 / gemv_mr / tiled_q4), the
// per-stream gate with its three RMSNorms, and the dilated depthwise short conv with the residual add.
// Also the host half of the layer that needs no Metal: the n-gram hash (NGramEmbedding, _splitmix64,
// _ngram_multipliers, _nth_prime_after, _ngram_tokens), so tests can check it without a GPU.
//
// Shapes are baked into indexing and loop bounds; the row count M, eps and the conv-state flag are run-time values
// (PleRt, buffer 7 of the gate and conv kernels). Pure C++ (no Metal types).
#pragma once

#include "kgen.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace kgen {

// ---- Host: the n-gram hash, bit-exact with the reference's Python int64 arithmetic.
uint64_t ple_splitmix64(uint64_t v);
bool ple_is_prime(uint64_t v);
uint64_t ple_nth_prime_after(uint64_t start, uint32_t count);
// Odd multipliers below 2 * half, half = (2^63 - 1) / vocab / 2, so token * multiplier stays below 2^63 for tokens < vocab.
std::vector<uint64_t> ple_ngram_multipliers(uint64_t vocab_size, uint32_t ngram_size, uint64_t seed);

struct PleHashConfig {
    uint64_t vocab_size = 248320;
    uint64_t ngram_vocab_size_base = 10000000;
    uint64_t seed = 1234;            // the reference default (config.json has none)
    uint32_t ngram_size = 3;
    uint32_t heads_per_ngram = 8;
    uint32_t ple_index = 0;          // position of the layer in ple_layer_ids
    int64_t eos = 248044;
};

struct PleHash {
    PleHashConfig cfg;
    uint32_t heads = 0;              // (ngram_size - 1) * heads_per_ngram
    std::vector<uint64_t> sizes;     // rows of head h's table: the (g + 1)-th prime >= base, g = ple_index * heads + h
    std::vector<uint64_t> offsets;   // running sum of sizes (the checkpoint's ngram_heads_offsets)
    std::vector<uint64_t> mults;     // ngram_size multipliers, seed + 10007 * ple_index

    explicit PleHash(const PleHashConfig& c);
    // The rows the M tokens read: rows[h * M + m] for head h (head-major). hist holds the ngram_size - 1 tokens before
    // them, oldest first (all EOS for a new sequence), and is advanced to end with the last of the M tokens. Throws
    // std::invalid_argument for a token outside [0, vocab_size), where the reference's int64 products could overflow.
    void rows(const int32_t* tokens, uint32_t M, std::vector<int64_t>& hist, uint32_t* rows_out) const;
};

// ---- GPU kernels.
struct PleShape {
    uint32_t D = 2048;      // hidden size: the stream width and the value width
    uint32_t HC = 4;        // hyper-connection streams; the key width is HC * D
    uint32_t E = 2048;      // ple_embed_dim: the gathered n-gram row width (input of key_proj and value_proj)
    uint32_t taps = 4;      // ple_conv_kernel_size
    uint32_t dil = 3;       // conv dilation (= ngram_size); the conv state holds (taps - 1) * dil rows
    bool key_a16 = false;   // key_proj / value_proj weight words 8-byte aligned: aligned loads in the 64-row tiles
    bool val_a16 = false;
};

constexpr uint32_t PLE_GATE_TG = 256u;   // threads per (row, stream) of the gate kernel
constexpr uint32_t PLE_CONV_TG = 256u;   // threads per threadgroup of the conv kernel (along the HC * D channels)

// struct PleRt { uint M; float eps; uint state_valid; uint pad; }. Needs prelude() before it.
std::string ple_helpers();
// One threadgroup of PLE_GATE_TG threads per (row m, stream s), grid M * HC:
//   key  = RMSNorm(K[m, s]) * wk[s], query = RMSNorm(H[m, s]) * wq[s], g = key . query / sqrt(D),
//   sig  = sigmoid(sign(g) * sqrt(max(|g|, 1e-6))), gated = sig * V[m],
//   K[m, s] = RMSNorm(gated) * wc[s]   (in place: the conv input), SIG[m * HC + s] = sig.
// Buffers: K float [M, HC, D] (0), V float [M, D] (1), H float [M, HC, D] (2), wk, wq, wc float [HC * D] (3, 4, 5),
// SIG float [M, HC] (6), PleRt (7).
std::string ple_gate(const std::string& name, uint32_t D, uint32_t HC);
// Grid (HC * D / PLE_CONV_TG, M + (taps - 1) * dil) threadgroups of (PLE_CONV_TG, 1). Rows r < M:
//   H[r, c] += SIG[r, c / D] * V[r, c % D] + silu(sum_j CW[c, j] * full[r + j * dil, c]),
// full = the (taps - 1) * dil state rows (zeros when !state_valid), then NC's M rows. Rows r >= M write the new state:
// ST_OUT[r - M] = full[r]. Buffers: H (0), NC float [M, HC * D] (1), V (2), SIG (3), CW float [HC * D, taps] (4),
// ST_IN (5), ST_OUT (6) float [(taps - 1) * dil, HC * D], PleRt (7).
std::string ple_conv(const std::string& name, uint32_t D, uint32_t HC, uint32_t taps, uint32_t dil);

// Kernel roles of ple_library, in the order of Library::kernels. The projections take the gemv1 / gemv_mr / tiled_q4
// bindings: W, S, B (0, 1, 2), X half [M, E] (3), Y float [M, N] (4), and for the tiles QmmParams (5).
//   KEY1/VAL1: 1 row, grid N / 8 threadgroups of 128.   KEY2..4/VAL2..4: 2..4 rows, grid N / 8, 128 (TN = 2).
//   KEYT/VALT: any M, grid (N / 64, ceil(M / 64)), 128.
//   KEYR/VALR: 1..PLE_ROWS_MR rows, QmmParams (5) at run time, grid N / 8, (32, 4): gemv_rows (kgen_rows.hpp), one
//   binary for every row count, so each row gets its one-row bits (decode and speculative verify). KEYR1/VALR1: the
//   same template for one row (MR = 1; per row the same bits).
constexpr uint32_t PLE_ROWS_MR = 4;
enum PleRole : int {
    PL_KEY1 = 0, PL_KEY2, PL_KEY3, PL_KEY4, PL_KEYT,
    PL_VAL1, PL_VAL2, PL_VAL3, PL_VAL4, PL_VALT,
    PL_GATE, PL_CONV, PL_KEYR, PL_VALR, PL_KEYR1, PL_VALR1, PL_COUNT
};
std::string ple_name(int role, const PleShape& s);
// D % (4 * PLE_GATE_TG) == 0, HC * D % PLE_CONV_TG == 0, E % 64 == 0, taps >= 1, dil >= 1.
bool ple_supported(const PleShape& s, std::string* why_not = nullptr);
// Every kernel above, kernels[i] = ple_name(i, s); the source starts with prelude(), gemv_helpers(), tiled_helpers().
// Empty source (and *why_not) when the shape is unsupported.
Library ple_library(const PleShape& s, std::string* why_not = nullptr);

}  // namespace kgen
