// Kernel generator, recurrent (Gated DeltaNet) layer: the variants of the verify and speculative-decode paths that
// kgen_gdn.hpp and kgen_gdn_rest.hpp do not cover. The 2..8-row decode prework, the tree prework (narrow, <= 16 nodes,
// and wide, <= 192 nodes), the path replay prework (narrow and wide, every GDN_REPLAY_FLAG_* mode), the lazy prework and
// recurrences that fold the previous round's replay into the verify, the tree recurrence without recording, the 8-node
// Tree-WY verify at every node count, the Tree-WY factor and verify for wide trees of up to 64 nodes, and the
// heavy-light tree recurrence for wide trees of up to 192 nodes.
//
// Same conventions as kgen_gdn_rest.hpp: the layer's shapes (heads, head dims, conv width) are baked into indexing and
// loop bounds; values that feed float math (1/sqrt(Dk), eps, Dk as a divisor) and every row, node and path count stay
// run-time parameters, and every sum is taken in the order of the hand-written kernel it replaces, so the results match
// it bit for bit. Each kernel takes the bindings, parameter structs and grid of the hand-written kernel it replaces.
#pragma once

#include "kgen.hpp"
#include "kgen_gdn_rest.hpp"

#include <cstdint>
#include <string>

namespace kgen {

// GdnWideTreeRt, GdnWideReplayRt, GdnHlStep / GdnHlRt and GdnTreeWy64Rt (the layouts of WideTreePreworkParams,
// WidePathReplayParams, HlDfsStep / TreeGdnHlParams and GdnTreeWy64Params) and the round-to-nearest BF16 helper of the checkpoint stacks. Needs prelude(), gdn_rest_helpers()
// and gdn_structs() before it.
std::string gdn_var_helpers();

// conv1d + SiLU, Q/K RMSNorm and gates over p.M consecutive rows, conv state written back (in place). Replaces
// qwen_gdn_prework_unified with FC_QWEN_GDN_F16 = FC_QWEN_GDN_PREFILL = false (dec_f32).
std::string gdn_prework_dec(const std::string& name, const GdnRestShape& s);
// Tree prework: the conv taps of node t come from its parent chain, the conv state is read, not written. Narrow:
// min(p.M, 16) nodes, TreeParams at buffer 14. Wide: 8 nodes per threadgroup row from wp.start_node, <= 192 nodes,
// GdnWideTreeRt at buffer 15. Replaces qwen_gdn_prework_tree_unified (FC_QWEN_GDN_WIDE false / true).
std::string gdn_prework_tree(const std::string& name, const GdnRestShape& s, bool wide);
// Prework replayed along a path (path[t] = source row of replay row t), conv state written back, with the flags of the
// path parameters read at run time (bit 0: Q heads only shift the conv state; bit 1: every head only shifts it).
// Narrow: min(p.M, 16) rows, GdnReplayRt at buffer 14. Wide: min(len or p.M, 192) rows, GdnWideReplayRt at buffer 15.
// Replaces qwen_gdn_prework_replay_unified (FC_QWEN_GDN_WIDE false / true).
std::string gdn_replay(const std::string& name, const GdnRestShape& s, bool wide);
// Replay of the previous round's accepted path (rows 0..), conv state committed, then this round's verify rows (rows
// 16..) as a chain or a tree. Replaces qwen_gdn_prework_lazy.
std::string gdn_prework_lazy(const std::string& name, const GdnRestShape& s);
// Recurrence variants, 4 value rows per simdgroup. lazy: replay min(pr.len, 16) rows and commit the BF16 state with
// stochastic rounding, then verify rows 16.. without writing the state; slots == 0 verifies a chain of p.M rows
// (qwen_gdn_recurrence_lazy), slots 1, 2 or 4 a tree with that many checkpoint slots
// (qwen_gdn_recurrence_tree_lazy_unified, FC_QWEN_GDN_SLOTS). !lazy (slots 4): a tree of min(p.M, 16) nodes from rows
// 0.., state read only (qwen_gdn_recurrence_tree).
std::string gdn_rec_var(const std::string& name, const GdnRestShape& s, uint32_t slots, bool lazy);
// Heavy-light tree recurrence over the DFS step list of TreeGdnHlParams (GdnHlRt at buffer 8, <= 192 steps) with a BF16
// checkpoint stack of 4 slots (threadgroup (32, 4, 1)) or 7 slots (threadgroup (32, 2, 1)); the state is read, not
// written. Replaces qwen_gdn_recurrence_tree_hl_bf16_unified (FC_QWEN_GDN_SLOTS 4 / 7).
std::string gdn_rec_hl(const std::string& name, const GdnRestShape& s, uint32_t slots);
// Tree-WY over WideDag::mask64 trees (<= 64 nodes): the factors of each value head (T from the 64x64 masked system,
// W, Utilde, the masked Q K^T, gamma and decay), then the verify (y and u for the rank-L commit). Replace
// qwen_gdn_tree_wy_factor_m64 and qwen_gdn_tree_wy_verify_m64.
std::string gdn_wy64_factor(const std::string& name, const GdnRestShape& s);
std::string gdn_wy64_verify(const std::string& name, const GdnRestShape& s);

// GV_VERIFY8 is kgen::tree_wy_verify (kgen_gdn.hpp), which takes qwen_gdn_tree_wy_verify_m8's bindings at every node
// count 1..8.
enum GdnVarRole : int {
    GV_PREWORK_DEC = 0, GV_PREWORK_TREE, GV_PREWORK_TREE_WIDE, GV_REPLAY, GV_REPLAY_WIDE, GV_PREWORK_LAZY, GV_REC_LAZY,
    GV_REC_TREE_LAZY_S1, GV_REC_TREE_LAZY_S2, GV_REC_TREE_LAZY_S4, GV_REC_TREE, GV_VERIFY8, GV_WY64_FACTOR, GV_WY64_VERIFY,
    GV_REC_TREE_HL_S4, GV_REC_TREE_HL_S7, GV_COUNT
};
std::string gdn_var_name(int role, const GdnRestShape& s);
bool gdn_var_supported(const GdnRestShape& s, std::string* why_not = nullptr);

// Every kernel above for one layer shape, kernels[i] = gdn_var_name(i, s). With with_prelude the source starts with
// prelude() and gdn_rest_helpers(); without it the caller puts both in front (for one library with gdn_rest_library's
// kernels: gdn_rest_library(s, true).source + gdn_var_library(s, false).source). Empty source when the shape is
// unsupported.
Library gdn_var_library(const GdnRestShape& s, bool with_prelude = true, std::string* why_not = nullptr);

}  // namespace kgen
