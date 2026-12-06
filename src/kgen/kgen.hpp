// Kernel generator: writes Metal source for a model's shapes at load time.
//
// Each template emits one kernel with N and K baked into indexing and loop bounds; values that feed float math
// (eps, row counts, the norm length) stay run-time parameters so results match the hand-written kernels bit for bit.
// Pure C++ (no Metal types): the engine compiles the returned source with newLibraryWithSource.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace kgen {

// Shared definitions every generated library starts with.
std::string prelude();

// ---- 8-row Q4 g64 GEMM on 8x8 simdgroup matrices (decode verify rounds, small drafter rounds).
struct GemmQ4 {
    std::string name;
    uint32_t M = 8, N = 0, K = 0;
    uint32_t NW = 1;              // weights sharing X (2: gate and up with SwiGLU)
    uint32_t TN = 1, KS = 8, SK = 1;
    std::string epi;              // swiglu | partial | store | argmax
    bool rt_k = false, aligned = true;
    std::vector<uint32_t> segs;   // several matrices in one kernel (store only)
    std::string red_sum = "loop"; // loop | direct
    uint32_t red_pad = 64;
    bool rt_shape = false;
    int row_guard = -1;           // buffer index of QmmParams for run-time row guards, -1 for none
};
std::string gemm_q4(const GemmQ4& g);

// h += sum of SK split-K partials, plus one partial sum of squares per threadgroup (pass 1 of RMSNorm).
std::string reduce_add_sumsq(const std::string& name, uint32_t M, uint32_t N, uint32_t SK, uint32_t TG, bool rt_rows = false);
// x = h * rsqrt(mean(h^2) + eps) * w as half (pass 2 of RMSNorm); N and eps at run time.
std::string rms_apply(const std::string& name);

// ---- 1..4-row GEMV.
std::string gemv_helpers();
std::string gemv1(const std::string& name, uint32_t N, uint32_t K, uint32_t NW, uint32_t SK, const std::string& epi);
std::string gemv_mr(const std::string& name, uint32_t N, uint32_t K, uint32_t MR, uint32_t TN, uint32_t NW, bool f16_inner,
                    uint32_t SK, const std::string& epi, const std::string& outer = "", bool row_guard = false);
// 1 row: h += split-K partials, RMSNorm, in one threadgroup of TG threads.
std::string reduce1_norm(const std::string& name, uint32_t N, uint32_t SK, uint32_t TG);

// ---- 64-row tiled GEMM (prefill).
std::string tiled_helpers();
std::string tiled_q4(const std::string& name, uint32_t N, uint32_t K, uint32_t BN, uint32_t NW, const std::string& epi, bool aligned);

// ---- 8/16/24-row blocks (9..48 rows and prefill remainders).
struct GemmNb {
    std::string name;
    uint32_t N = 0, K = 0, NW = 1, TN = 1, NB = 1;
    std::string epi;              // swiglu | residual | store
    bool aligned = true;
    uint32_t KS = 8;
    uint32_t SK = 1;              // > 1: one 8-row block, K split over threadgroups (z), partials at stride M * N
    std::vector<uint32_t> segs;
    std::string red_sum = "loop";
    int pidx = -1;
};
std::string gemm_q4_nb(const GemmNb& g);

// ---- Libraries.
struct Library {
    std::string source;
    std::vector<std::string> kernels;   // every kernel name in the source, in order
};

// The MLP block (gate/up with SwiGLU, down, residual, next RMSNorm) at every row count, for hidden size H and
// intermediate size I. Empty source when a template's shape constraint does not hold.
Library mlp_library(uint32_t H, uint32_t I, std::string* why_not = nullptr);

// Gate/up with SwiGLU for every row count, for gate and up matrices of N outputs and K inputs. One kernel per role:
// 1, 2, 3 and 4 rows (GEMV), 8-row blocks, 16- and 24-row blocks, and 64-row tiles, the last four for aligned (A16) and
// byte-wise (U) weight loads. All guard rows at or past QmmParams.M (buffer 8) and leave those rows unwritten.
enum SwigluRole : int { SW1 = 0, SW2, SW3, SW4, SW8_A16, SW8_U, SW16_A16, SW16_U, SW24_A16, SW24_U, SWT_A16, SWT_U, SW_COUNT };
std::string swiglu_name(int role, uint32_t N, uint32_t K);
bool swiglu_supported(uint32_t N, uint32_t K, std::string* why_not = nullptr);

// h = (add_residual ? h : 0) + sum of SK split-K partials at stride M * N, in the engine's order.
std::string sk_reduce(const std::string& name, uint32_t N, uint32_t SK);

// A Q4 linear layer y = x W^T (store, or residual add into y) for every row count, for N outputs and K inputs, in the
// engine's tile choices: 1 row, 2 and 3 rows (GEMV), 8-row blocks, 16- and 24-row blocks, 64-row tiles, and the split-K
// partials (1 row with 2 splits, 2, 3 and 8 rows with sk(K) splits) with their reducers. Block and tile kernels exist
// for aligned (A16) or byte-wise (U) weight loads; a set is generated for one of the two.
enum LinearRole : int {
    LIN1_ST = 0, LIN1_RES, LIN1_P, LIN2_ST, LIN2_RES, LIN2_P, LIN3_ST, LIN3_RES, LIN3_P,
    LIN8_ST, LIN8_RES, LIN8_P, LIN16_ST, LIN16_RES, LIN24_ST, LIN24_RES, LINT_ST, LINT_RES, LIN_RED1, LIN_RED,
    LIN8_P8, LIN_RED8,   // 8-row partials with 8 splits and their reducer (the DFlash drafter's long-K layers)
    LIN_COUNT
};
constexpr uint32_t LIN_ALL = (1u << LIN_COUNT) - 1u;
inline uint32_t linear_sk(uint32_t K) { return K >= 12288u ? 4u : 2u; }   // split count for 2..8 rows (1 row uses 2)
std::string linear_name(int role, uint32_t N, uint32_t K, bool a16);
bool linear_supported(uint32_t N, uint32_t K, std::string* why_not = nullptr);
struct LinearShape { uint32_t N, K; bool a16; uint32_t roles = LIN_ALL; };   // roles: bit mask of LinearRole

// One library for the engine: the SwiGLU set for each (N, K) in swiglu_shapes, plus the rest of the MLP block for
// (H, I) when mlp_library's constraints hold (*mlp_ok). Throws when a SwiGLU shape is unsupported.
Library engine_library(const std::vector<std::pair<uint32_t, uint32_t>>& swiglu_shapes, uint32_t H, uint32_t I, bool* mlp_ok,
                       std::string* why_not_mlp);
// The same plus a linear set for each shape in linear_shapes (throws when one is unsupported).
Library engine_library(const std::vector<std::pair<uint32_t, uint32_t>>& swiglu_shapes, const std::vector<LinearShape>& linear_shapes,
                       uint32_t H, uint32_t I, bool* mlp_ok, std::string* why_not_mlp);

// The four libraries the Python reference generator wrote, for byte-for-byte comparison (tests and dumps only).
std::string ref_mlp8(uint32_t H, uint32_t I);
std::string ref_gemv(uint32_t H, uint32_t I);
std::string ref_tiled(uint32_t H, uint32_t I);
std::string ref_nb(uint32_t H, uint32_t I);

}  // namespace kgen
