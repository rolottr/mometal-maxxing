// Kernel generator, recurrent (Gated DeltaNet) layer: the qkv+z and a/b input projections, the tree and linear prework (conv
// taps, SiLU, Q/K RMSNorm, gates), the decode recurrence, the Tree-WY verify, the gated RMSNorm, and the output projection
// with split-K, residual and the post-attention RMSNorm. Same conventions as kgen.hpp: shapes are baked into indexing and
// loop bounds; values that feed float math (rsqrt of Dk, eps, divisions by Dk or Dv) stay run-time parameters.
#pragma once

#include "kgen.hpp"

#include <cstdint>
#include <string>

namespace kgen {

// One recurrent layer: Hk key heads of Dk channels, Hv value heads of Dv channels, hidden size `hidden`.
struct GdnShape {
    uint32_t hidden = 0, Hk = 0, Hv = 0, Dk = 0, Dv = 0;
    uint32_t C() const { return 2 * Hk * Dk + Hv * Dv; }   // channels of the qkv projection and the conv
};

// The parameter structs the recurrent kernels bind: GdnPrepParams, GdnNormParams, TreeParams, GdnTreeWyParams.
std::string gdn_structs();

// Tree prework: conv taps of each node from its parent chain, SiLU, Q/K RMSNorm with the 1/sqrt(Dk) scales, and the gates
// g and beta per value head. Dk == Dv == 128 (one thread per channel). mode "linear" returns prework_linear instead.
std::string prework_tree(const std::string& name, const GdnShape& d, const std::string& mode = "tree");
// Decode prework for up to 8 consecutive tokens: the conv taps slide through the conv state, which is written back.
std::string prework_linear(const std::string& name, const GdnShape& d);
// Decode recurrence, one token after another, with the state committed to BF16 by stochastic rounding. Also defines
// GdnRecParams and the rounding helpers, so it goes into a library at most once.
std::string recurrence_seq(const std::string& name, const GdnShape& d);
// Tree-WY verify over up to 8 tree nodes: one value head and 32 value channels per threadgroup, BF16 state read once.
std::string tree_wy_verify(const std::string& name, const GdnShape& d);
// out = RMSNorm(y) * w * SiLU(z) per (row, value head), as half.
std::string gated_norm(const std::string& name, const GdnShape& d);

// The 8-row tree-verify layer. Library::kernels is indexed by GdnRole, in source order.
enum GdnRole : int { GDN_QKVZ = 0, GDN_AB, GDN_PREWORK, GDN_VERIFY, GDN_NORM, GDN_OUT, GDN_P1, GDN_P2, GDN_COUNT };
// Split-K factor of the output projection (K = Hv * Dv).
uint32_t gdn_out_sk(const GdnShape& d);
// Prelude, structs, and one kernel per role; aligned picks 16-byte (_a16) or byte-wise (_u) weight loads. The source is
// byte-identical to what gen_gdn.py's __main__ writes for the same shape (ALIGNED16=1 or 0). Throws std::invalid_argument
// when a template's shape constraint does not hold.
Library gdn_library(const GdnShape& d, bool aligned);

}  // namespace kgen
