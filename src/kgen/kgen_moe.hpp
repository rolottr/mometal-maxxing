// Kernel generator, sparse MoE block (Qwen4 layers.py SparseMoeBlock, mlx_lm SwitchGLU): the router, top-k with the
// softmax of the selected logits and the shared-expert gate, and the expert MLPs over mlx affine 4-bit (group 64)
// weights, for one model's shapes.
//
// Three paths share the router and top-k kernels (router GEMV up to 8 rows, float simdgroup-matrix GEMM above):
//   decode (1..MOE_DECODE_MAX_ROWS rows): one Q4 GEMV per (token, expert) slot for gate/up with SwiGLU, then one
//     kernel per (output block, token) that runs the K + 1 down GEMVs of that token and sums them in slot order;
//   grouped (any row count up to max_rows; the engine uses it above 8 rows): the (token, expert) slots are bucketed by
//     expert (count, offset, slot list in token order, work items of at most BM rows of one expert), the gate/up and
//     down projections run per work item, and a reduce adds each token's K + 1 slot outputs in slot order. Two
//     flavours: grouped GEMV (BM = MOE_BMV = 8, float GEMVs that read the item's weight rows once; up to
//     MOE_GEMV_MAX_ROWS rows) and tiled (BM = MOE_BM = 32, Q4 dequantized to half in threadgroup memory, half
//     simdgroup-matrix multiplies with float accumulation; above that).
// The shared expert is expert index E in every path (its own, unstacked tensors); its slot is the last of each token.
// Slots of a token are ordered by ascending expert id, so every sum has a fixed order that does not depend on
// scheduling, and a token's result does not depend on the other rows of the call. Each weight-reading kernel exists for
// 16-byte aligned weight words (A16) and for any byte offset (U); scales and biases are always read byte-wise. The
// tiled kernels dequantize as one half fma (q * scale + bias): exact inputs and one rounding when the bf16 scales and
// biases lie in half's normal range (they lie in [1e-3, 2.5] for Qwen4-35B-A3B).
//
// D, E, K, I and the row bounds are baked in; the row count M is a run-time value (MoeRt at the buffer index given
// per kernel). Rows at or past M are neither read nor written.
#pragma once

#include "kgen.hpp"

#include <cstdint>
#include <string>

namespace kgen {

struct MoeShape {
    uint32_t D = 2048;         // hidden size
    uint32_t E = 256;          // routed experts
    uint32_t K = 8;            // experts per token
    uint32_t I = 512;          // routed expert intermediate size
    uint32_t SI = 512;         // shared expert intermediate size (must equal I)
    uint32_t max_rows = 512;   // largest M
};

// Launch geometry the engine side uses (every kernel runs 128 threads per threadgroup except where noted).
constexpr uint32_t MOE_DECODE_MAX_ROWS = 8;   // rows the decode-path kernels handle in one call
constexpr uint32_t MOE_GEMV_MAX_ROWS = 96;    // above 8 and up to this many rows: grouped GEMV path; above: tiled
constexpr uint32_t MOE_R1_ROWS = 2;           // router GEMV: expert rows per threadgroup; grid E / MOE_R1_ROWS
constexpr uint32_t MOE_RT_BM = 32;            // router GEMM tile: rows; grid (E / MOE_RT_BN, ceil(M / MOE_RT_BM))
constexpr uint32_t MOE_RT_BN = 64;            //   experts
constexpr uint32_t MOE_TOPK_ROWS = 4;         // top-k: rows per threadgroup (one simdgroup each); grid ceil(M / 4)
constexpr uint32_t MOE_SORT_TG = 1024;        // bucket sort: one threadgroup of this many threads
constexpr uint32_t MOE_GU1_R = 2;             // decode gate/up: rows per simdgroup; grid (I / (4 * R), M * (K + 1))
constexpr uint32_t MOE_DN1_R = 2;             // decode down: rows per simdgroup; grid (D / (4 * R), M)
constexpr uint32_t MOE_BM = 32;               // prefill GEMM: rows per work item
constexpr uint32_t MOE_GU_BN = 64;            // prefill gate/up: columns of gate and of up per threadgroup; grid (I / 64, items)
constexpr uint32_t MOE_DN_BN = 128;           // prefill down: columns per threadgroup; grid (D / 128, items)
constexpr uint32_t MOE_RED_TG = 256;          // reduce: threads per threadgroup; grid (ceil(D / 4 / 256), M)
constexpr uint32_t MOE_BMV = 8;               // grouped GEMV: rows per work item
constexpr uint32_t MOE_GUV_R = 2;             // grouped GEMV gate/up: rows per simdgroup; grid (I / (4 * R), items)
constexpr uint32_t MOE_DNV_R = 4;             // grouped GEMV down: rows per simdgroup; grid (D / (4 * R), items)
constexpr uint32_t MOE_BM64 = 64;             // 64-row tiled path: rows per work item; gate/up grid (I / 32, items), down
                                              //   (D / 64, items)

// Upper bound on the work items (sum over experts of ceil(rows / BM), shared expert included) for M rows.
uint32_t moe_max_items(const MoeShape& s, uint32_t M, uint32_t BM);

// Kernel roles of moe_library, in the order of Library::kernels.
enum MoeRole : int {
    MOE_ROUTER1_A16 = 0, MOE_ROUTER1_U,   // router GEMV, 1..8 rows: L[m, e] = x[m] . router[e] in float32
    MOE_ROUTERT_A16, MOE_ROUTERT_U,       // router GEMM on float simdgroup matrices, any M
    MOE_TOPK_A16, MOE_TOPK_U,             // top-K (ties: lower expert id), softmax of the K logits, sigmoid shared gate
    MOE_SORT,                             // bucket the M * K slots by expert; work items; shared slots appended
    MOE_GU1_A16, MOE_GU1_U,               // decode gate/up + SwiGLU per slot -> mid half [M * (K + 1), I]
    MOE_DN1_A16, MOE_DN1_U,               // decode down per token, weighted sum in slot order -> y float [M, D]
    MOE_GUT_A16, MOE_GUT_U,               // prefill gate/up + SwiGLU per work item -> mid half at sorted positions
    MOE_DNT_A16, MOE_DNT_U,               // prefill down per work item -> raw slot outputs float [M * (K + 1), D]
    MOE_REDUCE,                           // y[m] = sum_k w[m, k] * slot[m * K + k] + sg[m] * slot[M * K + m]
    MOE_SORT8,                            // MOE_SORT with work items of up to MOE_BMV rows
    MOE_GUV_A16, MOE_GUV_U,               // grouped GEMV gate/up + SwiGLU per work item -> mid at sorted positions
    MOE_DNV_A16, MOE_DNV_U,               // grouped GEMV down per work item -> raw slot outputs
    MOE_SORT64,                           // MOE_SORT with work items of MOE_BM64 rows; an expert's last 1..MOE_BM rows
                                          //   form an item of a second list (for GUT/DNT) instead
    MOE_GUT64_A16, MOE_GUT64_U,           // MOE_GUT on 64-row work items (64 x (32 + 32) tiles)
    MOE_DNT64_A16, MOE_DNT64_U,           // MOE_DNT on 64-row work items (64 x 64 tiles)
    MOE_COUNT
};
std::string moe_name(int role, const MoeShape& s);
bool moe_supported(const MoeShape& s, std::string* why_not = nullptr);

// MoeRt (the run-time row count) and the load helpers. Needs prelude() and gemv_helpers() before it.
std::string moe_helpers();

// Every kernel above for one shape, kernels[i] = moe_name(i, s); the source starts with prelude(), gemv_helpers() and
// moe_helpers(). Throws std::invalid_argument when the shape is unsupported.
Library moe_library(const MoeShape& s);

// Buffer bindings (all kernels take MoeRt last):
//   ROUTER1/ROUTERT: 0 router bf16 [E, D], 1 x half [M, D], 2 logits float [M, E], 3 MoeRt
//   TOPK: 0 logits, 1 x, 2..4 shared_expert_gate w/s/b, 5 idx uint [M, K], 6 w float [M, K], 7 sg float [M], 8 MoeRt
//   SORT: 0 idx, 1 sorted uint [M * (K + 1)], 2 items uint4 [moe_max_items], 3 n_items uint [1],
//         4 counts uint [2 * (E + 1)] (count then offset per expert, shared last), 5 MoeRt
//   GU1:  0..2 gate w/s/b, 3..5 up, 6..8 shared gate, 9..11 shared up, 12 x, 13 idx, 14 mid half [M * (K + 1), I], 15 MoeRt
//   DN1:  0..2 down w/s/b, 3..5 shared down, 6 mid, 7 idx, 8 w, 9 sg, 10 y float [M, D], 11 MoeRt
//   GUT:  0..11 as GU1, 12 x, 13 sorted, 14 items, 15 n_items, 16 mid (row = sorted position), 17 MoeRt
//   DNT:  0..5 as DN1, 6 mid, 7 sorted, 8 items, 9 n_items, 10 slot outputs float [M * (K + 1), D], 11 MoeRt
//   REDUCE: 0 slot outputs, 1 w, 2 sg, 3 y, 4 MoeRt
//   SORT8, GUV, DNV: as SORT, GUT, DNT (SORT8 items hold at most MOE_BMV rows)
//   SORT64, GUT64, DNT64: as SORT, GUT, DNT (SORT64 items hold at most MOE_BM64 rows); SORT64 also takes 6 the second
//         list uint4 [E + 1] and writes its count to n_items[1]

}  // namespace kgen
