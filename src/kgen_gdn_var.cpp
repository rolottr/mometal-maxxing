// Kernel generator templates, recurrent layer: verify and speculative-decode variants. See kgen_gdn_var.hpp.
#include "kgen_gdn_var.hpp"
#include "kgen_gdn.hpp"
#include "kgen_util.hpp"

#include <utility>
#include <vector>

namespace kgen {
using namespace kgen::util;

namespace {

// What every template here assumes (the constraints of kgen_gdn_rest): one channel per thread across a 128-thread
// threadgroup (Dk = 128, Dv <= 128), 4 Dk values per lane in the recurrences, 32 value rows per threadgroup in the
// Tree-WY kernels, GQA with Hv a multiple of Hk, and the engine's 3-row conv state.
void check_layer(const GdnRestShape& s, const char* what) { check(gdn_var_supported(s), what); }

std::string tag(const GdnRestShape& s) { return F("k$x$_v$x$", s.Hk, s.Dk, s.Hv, s.Dv); }

std::string consts(const GdnRestShape& s) {
    return F("constexpr uint HK = $u, DK = $u, HV = $u, DV = $u, C = $u, KEY = $u;", s.Hk, s.Dk, s.Hv, s.Dv, s.C(), s.Hk * s.Dk);
}

// Bindings 0..13 of the hand-written prework kernels (decode, tree, replay).
const char* kPrepArgs = R"K(const device float* qkv_in [[buffer(0)]], const device ushort* conv_w [[buffer(1)]],
    const device float* conv_state_in [[buffer(2)]], device float* conv_state_out [[buffer(3)]], device float* qkv_conv_out [[buffer(4)]],
    device float* q_out [[buffer(5)]], device float* k_out [[buffer(6)]], const device float* a_in [[buffer(7)]],
    const device float* b_in [[buffer(8)]], const device ushort* A_log [[buffer(9)]], const device ushort* dt_bias [[buffer(10)]],
    device float* g_out [[buffer(11)]], device float* beta_out [[buffer(12)]], constant GdnPrepRt& p [[buffer(13)]])K";

const char* kTidArgs = R"K(uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])K";

// The four simdgroup partials of the Q/K sum of squares, in the order of the hand-written kernel: paired (decode) or
// left to right (tree, replay, lazy).
const char* kSumPair = "(smem[0] + smem[1]) + (smem[2] + smem[3])";
const char* kSumSeq = "smem[0] + smem[1] + smem[2] + smem[3]";

// The conv weights of channel c.
std::string conv_wts(const char* ind) {
    return F(R"K($const float w0 = bf16f(conv_w[c * 4u + 0u]), w1 = bf16f(conv_w[c * 4u + 1u]);
$const float w2 = bf16f(conv_w[c * 4u + 2u]), w3 = bf16f(conv_w[c * 4u + 3u]);)K",
             ind, ind);
}

// The 3-row conv state of channel c from `src`.
std::string conv_load(const char* ind, const char* src) {
    return F("$float s0 = $[c], s1 = $[C + c], s2 = $[2u * C + c];", ind, src, src, src);
}
std::string conv_store(const char* ind, const char* dst) {
    return F("$$[c] = s0; $[C + c] = s1; $[2u * C + c] = s2;", ind, dst, dst, dst);
}

// RMSNorm of sv over the 128 channels of a Q/K head, times qk_scale, stored to row `row` of `out`.
std::string qk_norm_store(const char* ind, const char* sum, const char* row) {
    return F(R"K($const float sq = simd_sum(sv * sv);
$if (lane == 0u) smem[sg] = sq;
$threadgroup_barrier(mem_flags::mem_threadgroup);
$const float tot = $;
$const float mul = rsqrt(tot / float(p.Dk) + p.eps) * qk_scale;
$out[((ulong)($) * HK + hk) * DK + tid] = sv * mul;
$threadgroup_barrier(mem_flags::mem_threadgroup);)K",
             ind, ind, ind, ind, sum, ind, ind, row, ind);
}

// Q/K head setup: is_k, hk, the channel c, the scale and the output.
const char* kQkHead = R"K(        const bool is_k = (tgid_x >= HK);
        const uint hk = is_k ? (tgid_x - HK) : tgid_x;
        const uint c = (is_k ? KEY : 0u) + hk * DK + tid;
        const float inv_scale = rsqrt(float(p.Dk));
        const float qk_scale = is_k ? inv_scale : (inv_scale * inv_scale);
        device float* out = is_k ? k_out : q_out;
        threadgroup float smem[4];)K";

// g = exp(-exp(A_log) * softplus(a + dt_bias)) and beta = sigmoid(b), from source row sgi to row dgi.
std::string gates(const char* ind, const char* cond, const char* sgi, const char* dgi, const char* a, const char* b) {
    return F(R"K($if ($) {
$    const ulong sgi = $, dgi = $;
$    g_out[dgi] = exp(neg_ea * softplus($[sgi] + dtb));
$    beta_out[dgi] = sigmoid($[sgi]);
$})K",
             ind, cond, ind, sgi, dgi, ind, a, ind, b, ind);
}
const char* kGateInit = R"K(float neg_ea = 0.0f, dtb = 0.0f;
    if (tid == 0u) { neg_ea = -exp(bf16f(A_log[hv])); dtb = bf16f(dt_bias[hv]); })K";

// Conv taps of tree node t from its parent chain in `src` (parent -1 is the newest conv state row cs2, -2 and -3 older).
std::string tree_taps(const char* ind, bool wide, const char* src) {
    const std::string chain = wide ? F(R"K($const int p1 = int(wp.parent[t]);
$const int p2 = (p1 >= 0 && p1 < 192) ? int(wp.parent[p1]) : (p1 - 1);
$const int p3 = (p2 >= 0 && p2 < 192) ? int(wp.parent[p2]) : (p2 - 1);)K",
                                       ind, ind, ind)
                                   : F(R"K($const int p1 = tp.parent[t];
$const int p2 = (p1 >= 0) ? tp.parent[p1] : (p1 - 1);
$const int p3 = (p2 >= 0) ? tp.parent[p2] : (p2 - 1);)K",
                                       ind, ind, ind);
    return chain + "\n" + F(R"K($const float x3 = (p3 >= 0) ? $[(ulong)p3 * C + c] : ((p3 == -3) ? cs0 : ((p3 == -2) ? cs1 : cs2));
$const float x2 = (p2 >= 0) ? $[(ulong)p2 * C + c] : ((p2 == -2) ? cs1 : cs2);
$const float x1 = (p1 >= 0) ? $[(ulong)p1 * C + c] : cs2;
$const float x0 = $[(ulong)t * C + c];)K",
                            ind, src, ind, src, ind, src, ind, src);
}
const char* kTreeConv = "silu(fma(x3, w0, fma(x2, w1, fma(x1, w2, x0 * w3))))";
const char* kSeqConv = "silu(fma(s0, w0, fma(s1, w1, fma(s2, w2, x * w3))))";

// Path element i of the narrow (uint[16]) or wide (ushort[192]) replay parameters.
std::string path_at(bool wide, const std::string& i) { return wide ? "uint(pr.path[" + i + "])" : "pr.path[" + i + "]"; }

// The conv state of channel c after the first M_len path rows, without the conv, written back.
std::string conv_shift(const char* ind, bool wide) {
    auto row = [&](const char* i) { return F("qkv_in[(ulong)$ * C + c]", path_at(wide, i)); };
    const std::vector<std::string> lines = {"if (M_len >= 3u) {",
                                            "    s0 = " + row("M_len - 3u") + ";",
                                            "    s1 = " + row("M_len - 2u") + ";",
                                            "    s2 = " + row("M_len - 1u") + ";",
                                            "} else if (M_len == 2u) {",
                                            "    s0 = s2;",
                                            "    s1 = " + row("0u") + ";",
                                            "    s2 = " + row("1u") + ";",
                                            "} else if (M_len == 1u) {",
                                            "    s0 = s1;",
                                            "    s1 = s2;",
                                            "    s2 = " + row("0u") + ";",
                                            "}",
                                            conv_store("", "conv_state_out")};
    std::string out;
    for (size_t i = 0; i < lines.size(); ++i) out += (i ? "\n" : "") + std::string(ind) + lines[i];
    return out;
}

// One recurrence row, 4 value rows per simdgroup, input row `in` and output row `out`:
// S = g S; delta = beta (v - S k); S += k delta^T; y = S q.
std::string rec_step(const char* in, const char* out) {
    return F(R"K(        const float g = g_in[(ulong)$ * HV + hv], beta = beta_in[(ulong)$ * HV + hv];
        const float4 kv = *((const device float4*)(k_in + ((ulong)$ * HK + hk) * DK + base_k));
        const float4 qv = *((const device float4*)(q_in + ((ulong)$ * HK + hk) * DK + base_k));
        const float4 vv = *((const device float4*)(qkv_conv + (ulong)$ * C + v_offset));
        s0 *= g; s1 *= g; s2 *= g; s3 *= g;
        const float d0 = simd_sum(dot(s0, kv)), d1 = simd_sum(dot(s1, kv)), d2 = simd_sum(dot(s2, kv)), d3 = simd_sum(dot(s3, kv));
        s0 = fma(kv, float4((vv.x - d0) * beta), s0); s1 = fma(kv, float4((vv.y - d1) * beta), s1);
        s2 = fma(kv, float4((vv.z - d2) * beta), s2); s3 = fma(kv, float4((vv.w - d3) * beta), s3);
        const float o0 = simd_sum(dot(s0, qv)), o1 = simd_sum(dot(s1, qv)), o2 = simd_sum(dot(s2, qv)), o3 = simd_sum(dot(s3, qv));
        if (lane == 0u) *((device float4*)(y_out + ((ulong)$ * HV + hv) * DV + dv0)) = float4(o0, o1, o2, o3);)K",
             in, in, in, in, in, out);
}

// The 4 x 4 state values of this lane (value rows dv0..dv0+3, keys base_k..base_k+3) from BF16 `src`.
std::string rec_state(const char* ind, const char* src, bool decl) {
    const char* t = decl ? "float4 " : "";
    return F(R"K($$s0 = gr_bf16x4(*((const device ushort4*)($ + st_base)));
$$s1 = gr_bf16x4(*((const device ushort4*)($ + st_base + DK)));
$$s2 = gr_bf16x4(*((const device ushort4*)($ + st_base + 2u * DK)));
$$s3 = gr_bf16x4(*((const device ushort4*)($ + st_base + 3u * DK)));)K",
             ind, t, src, ind, t, src, ind, t, src, ind, t, src);
}

const char* kSimdFrag = "const uint qid = lane >> 2, fm = (qid & 4u) + ((lane >> 1) & 3u), fn = (qid & 2u) * 2u + (lane & 1u) * 2u;";

}  // namespace

std::string gdn_var_helpers() {
    return R"K(struct GdnWideTreeRt { uint start_node; uint num_nodes; uint total_nodes; uint pad0; short parent[192]; };
struct GdnWideReplayRt { uint len; uint pre_pos; uint Hkv; uint D; uint kv_bits; uint flags; uint pad1; uint pad2; ushort path[192]; };
struct GdnHlStep { ushort node_idx; uchar src_slot; uchar dst_slot; uchar flags; uchar pad; ushort out_idx; };
struct GdnHlRt { uint num_steps; uint input_base; uint max_slots; uint pad[5]; GdnHlStep steps[192]; };
struct GdnTreeWy64Rt { uint M; uint Hk; uint Hv; uint Dk; uint Dv; uint v_stride; uint v_offset; uint slot_base; uint out_base;
                       uint pad0; uint pad1; uint pad2; short parent[64]; ulong mask64[64]; };
// Round to nearest even BF16 (the checkpoint stacks of the tree recurrences); NaN quieted.
inline ushort4 gv_bf16x4_rne(float4 v) {
    const uint4 u = as_type<uint4>(v);
    const bool4 is_nan = (u & 0x7FFFFFFFu) > 0x7F800000u;
    const uint4 rne = u + 0x7FFFu + ((u >> 16u) & 1u);
    const uint4 nan_bits = (u & 0xFFFF0000u) | 0x00400000u;
    return ushort4(select(rne, nan_bits, is_nan) >> 16u);
}
)K";
}

// ------------------------------------------------------------------------------------------------ prework
std::string gdn_prework_dec(const std::string& name, const GdnRestShape& s) {
    check_layer(s, "gdn_prework_dec");
    std::string qk = kQkHead;
    return F(R"K(kernel void $($, uint2 tgid [[threadgroup_position_in_grid]],
    $) {
    $
    if (p.M == 0u) return;
    const uint tgid_x = tgid.x;
    if (tgid_x < 2u * HK) {   // a Q or K head: conv, SiLU, RMSNorm over the head, times 1/Dk (Q) or 1/sqrt(Dk) (K)
$
$
$
        for (uint t = 0u; t < p.M; t++) {
            const float x = qkv_in[(ulong)t * C + c];
            const float sv = $;
            s0 = s1; s1 = s2; s2 = x;
$
        }
$
        return;
    }
    const uint hv = tgid_x - 2u * HK;   // a V head: conv and SiLU per channel; the gates g and beta of the head
    if (hv >= HV) return;
    $
    for (uint d = tid; d < DV; d += 128u) {
        const uint c = 2u * KEY + hv * DV + d;
$
$
        for (uint t = 0u; t < p.M; t++) {
            const float x = qkv_in[(ulong)t * C + c];
            qkv_conv_out[(ulong)t * C + c] = $;
            s0 = s1; s1 = s2; s2 = x;
$
        }
$
    }
})K",
             name, kPrepArgs, kTidArgs, consts(s), qk, conv_wts("        "), conv_load("        ", "conv_state_in"), kSeqConv,
             qk_norm_store("            ", kSumPair, "t"), conv_store("        ", "conv_state_out"), kGateInit, conv_wts("        "),
             conv_load("        ", "conv_state_in"), kSeqConv,
             gates("            ", "d == 0u", "(ulong)t * HV + hv", "sgi", "a_in", "b_in"), conv_store("        ", "conv_state_out"));
}

std::string gdn_prework_tree(const std::string& name, const GdnRestShape& s, bool wide) {
    check_layer(s, "gdn_prework_tree");
    const std::string par = wide ? "constant GdnWideTreeRt& wp [[buffer(15)]]" : "constant TreeParams& tp [[buffer(14)]]";
    const std::string range = wide ? "const uint t_begin = wp.start_node + tgid.y * 8u;\n"
                                     "    const uint t_end = min(min(wp.start_node + wp.num_nodes, 192u), t_begin + 8u);"
                                   : "const uint t_begin = 0u, t_end = min(p.M, 16u);";
    return F(R"K(// Tree prework: the conv taps of node t come from its parent chain; the conv state is read, not written.
kernel void $($,
    $, uint2 tgid [[threadgroup_position_in_grid]], $) {
    $
    (void)conv_state_out;
    $
    if (t_begin >= t_end) return;
    const uint tgid_x = tgid.x;
    if (tgid_x < 2u * HK) {
$
$
        const float cs0 = conv_state_in[c], cs1 = conv_state_in[C + c], cs2 = conv_state_in[2u * C + c];
        for (uint t = t_begin; t < t_end; ++t) {
$
            const float sv = $;
$
        }
        return;
    }
    const uint hv = tgid_x - 2u * HK;
    if (hv >= HV || tid >= DV) return;
    const uint c = 2u * KEY + hv * DV + tid;
$
    const float cs0 = conv_state_in[c], cs1 = conv_state_in[C + c], cs2 = conv_state_in[2u * C + c];
    $
    for (uint t = t_begin; t < t_end; ++t) {
$
        qkv_conv_out[(ulong)t * C + c] = $;
$
    }
})K",
             name, kPrepArgs, par, kTidArgs, consts(s), range, kQkHead, conv_wts("        "), tree_taps("            ", wide, "qkv_in"), kTreeConv,
             qk_norm_store("            ", kSumSeq, "t"), conv_wts("    "), kGateInit, tree_taps("        ", wide, "qkv_in"), kTreeConv,
             gates("        ", "tid == 0u", "(ulong)t * HV + hv", "sgi", "a_in", "b_in"));
}

std::string gdn_replay(const std::string& name, const GdnRestShape& s, bool wide) {
    check_layer(s, "gdn_replay");
    const std::string par = wide ? "constant GdnWideReplayRt& pr [[buffer(15)]]" : "constant GdnReplayRt& pr [[buffer(14)]]";
    const std::string len = wide ? "(pr.len > 0u) ? min(pr.len, 192u) : min(p.M, 192u)" : "min(p.M, 16u)";
    return F(R"K(// Prework replayed along the path: replay row t reads source row path[t]; the conv state is written back. Flags: bit 0
// (GDN_REPLAY_FLAG_SKIP_Q_OUT) Q heads only shift the conv state; bit 1 (GDN_REPLAY_FLAG_CONV_STATE_ONLY) every head does.
kernel void $($,
    $, uint tgid [[threadgroup_position_in_grid]], $) {
    $
    const uint M_len = $;
    const bool skip_q = (pr.flags & 1u) != 0u, conv_only = (pr.flags & 2u) != 0u;
    const uint tgid_x = tgid;
    if (tgid_x < 2u * HK) {
$
$
        if (conv_only || (!is_k && skip_q)) {
$
            return;
        }
$
        for (uint t = 0u; t < M_len; ++t) {
            const float x = qkv_in[(ulong)$ * C + c];
            const float sv = $;
            s0 = s1; s1 = s2; s2 = x;
$
        }
$
        return;
    }
    const uint hv = tgid_x - 2u * HK;
    if (hv >= HV || tid >= DV) return;
    const uint c = 2u * KEY + hv * DV + tid;
$
    if (conv_only) {
$
        return;
    }
$
    $
    for (uint t = 0u; t < M_len; ++t) {
        const uint src_t = $;
        const float x = qkv_in[(ulong)src_t * C + c];
        qkv_conv_out[(ulong)t * C + c] = $;
        s0 = s1; s1 = s2; s2 = x;
$
    }
$
})K",
             name, kPrepArgs, par, kTidArgs, consts(s), len, kQkHead, conv_load("        ", "conv_state_in"), conv_shift("            ", wide),
             conv_wts("        "), path_at(wide, "t"), kSeqConv, qk_norm_store("            ", kSumSeq, "t"),
             conv_store("        ", "conv_state_out"), conv_load("    ", "conv_state_in"), conv_shift("        ", wide), conv_wts("    "),
             kGateInit, path_at(wide, "t"), kSeqConv,
             gates("        ", "tid == 0u", "(ulong)src_t * HV + hv", "(ulong)t * HV + hv", "a_in", "b_in"),
             conv_store("    ", "conv_state_out"));
}

std::string gdn_prework_lazy(const std::string& name, const GdnRestShape& s) {
    check_layer(s, "gdn_prework_lazy");
    return F(R"K(// Phase A replays the previous round's accepted rows (prev_*, path pr.path) into rows 0.. and commits the conv state;
// phase B runs this round's verify rows (cur_*) as a chain or a tree into rows 16.. and leaves the conv state alone.
kernel void $(const device float* prev_qkv [[buffer(0)]], const device float* cur_qkv [[buffer(1)]],
    const device ushort* conv_w [[buffer(2)]], device float* conv_state_io [[buffer(3)]], device float* qkv_conv_out [[buffer(4)]],
    device float* q_out [[buffer(5)]], device float* k_out [[buffer(6)]], const device float* prev_a [[buffer(7)]],
    const device float* prev_b [[buffer(8)]], const device float* cur_a [[buffer(9)]], const device float* cur_b [[buffer(10)]],
    const device ushort* A_log [[buffer(11)]], const device ushort* dt_bias [[buffer(12)]], device float* g_out [[buffer(13)]],
    device float* beta_out [[buffer(14)]], constant GdnPrepRt& p [[buffer(15)]], constant GdnReplayRt& pr [[buffer(16)]],
    constant TreeParams& tp [[buffer(17)]], uint tgid [[threadgroup_position_in_grid]], $) {
    $
    const uint n_pr = min(pr.len, 16u);
    const uint n_m = (tp.is_tree != 0u) ? min(p.M, 16u) : p.M;
    const uint tgid_x = tgid;
    if (tgid_x < 2u * HK) {
$
$
$
        if (n_pr > 0u) {
            if (is_k) {
                for (uint t = 0u; t < n_pr; t++) {
                    const float x = prev_qkv[(ulong)pr.path[t] * C + c];
                    const float sv = $;
                    s0 = s1; s1 = s2; s2 = x;
$
                }
            } else {   // the replay writes no y, so Q heads only shift the conv state
                for (uint t = 0u; t < n_pr; t++) {
                    const float x = prev_qkv[(ulong)pr.path[t] * C + c];
                    s0 = s1; s1 = s2; s2 = x;
                }
            }
$
        }
        if (tp.is_tree == 0u) {
            for (uint t = 0u; t < n_m; t++) {
                const float x = cur_qkv[(ulong)t * C + c];
                const float sv = $;
                s0 = s1; s1 = s2; s2 = x;
$
            }
        } else {
            const float cs0 = s0, cs1 = s1, cs2 = s2;
            for (uint t = 0u; t < n_m; t++) {
$
                const float sv = $;
$
            }
        }
        return;
    }
    const uint hv = tgid_x - 2u * HK;
    if (hv >= HV || tid >= DV) return;
    const uint c = 2u * KEY + hv * DV + tid;
$
$
    $
    if (n_pr > 0u) {
        for (uint t = 0u; t < n_pr; t++) {
            const uint src_t = pr.path[t];
            const float x = prev_qkv[(ulong)src_t * C + c];
            qkv_conv_out[(ulong)t * C + c] = $;
            s0 = s1; s1 = s2; s2 = x;
$
        }
$
    }
    if (tp.is_tree == 0u) {
        for (uint t = 0u; t < n_m; t++) {
            const float x = cur_qkv[(ulong)t * C + c];
            const uint dst_t = 16u + t;
            qkv_conv_out[(ulong)dst_t * C + c] = $;
            s0 = s1; s1 = s2; s2 = x;
$
        }
    } else {
        const float cs0 = s0, cs1 = s1, cs2 = s2;
        for (uint t = 0u; t < n_m; t++) {
$
            const uint dst_t = 16u + t;
            qkv_conv_out[(ulong)dst_t * C + c] = $;
$
        }
    }
})K",
             name, kTidArgs, consts(s), kQkHead, conv_wts("        "), conv_load("        ", "conv_state_io"), kSeqConv,
             qk_norm_store("                    ", kSumSeq, "t"), conv_store("            ", "conv_state_io"), kSeqConv,
             qk_norm_store("                ", kSumSeq, "16u + t"), tree_taps("                ", false, "cur_qkv"), kTreeConv,
             qk_norm_store("                ", kSumSeq, "16u + t"), conv_wts("    "), conv_load("    ", "conv_state_io"), kGateInit, kSeqConv,
             gates("            ", "tid == 0u", "(ulong)src_t * HV + hv", "(ulong)t * HV + hv", "prev_a", "prev_b"),
             conv_store("        ", "conv_state_io"), kSeqConv,
             gates("            ", "tid == 0u", "(ulong)t * HV + hv", "(ulong)dst_t * HV + hv", "cur_a", "cur_b"),
             tree_taps("            ", false, "cur_qkv"), kTreeConv,
             gates("            ", "tid == 0u", "(ulong)t * HV + hv", "(ulong)dst_t * HV + hv", "cur_a", "cur_b"));
}

// ------------------------------------------------------------------------------------------------ recurrences
std::string gdn_rec_var(const std::string& name, const GdnRestShape& s, uint32_t slots, bool lazy) {
    check_layer(s, "gdn_rec_var");
    check(lazy ? (slots == 0 || slots == 1 || slots == 2 || slots == 4) : (slots == 4), "gdn_rec_var slots");
    const bool tree = slots > 0;
    const char* st = lazy ? "state_io" : "state_in";
    const std::string args = std::string(lazy ? "device ushort* state_io [[buffer(5)]], device float* y_out [[buffer(6)]],\n"
                                                "    constant GdnRecRt& p [[buffer(7)]], constant GdnReplayRt& pr [[buffer(8)]]"
                                              : "const device ushort* state_in [[buffer(5)]], device float* y_out [[buffer(6)]],\n"
                                                "    constant GdnRecRt& p [[buffer(7)]], device ushort* state_out [[buffer(8)]]") +
                             (tree ? ", constant TreeParams& tp [[buffer(9)]]" : "") + ", uint3 gid [[thread_position_in_grid]],\n    " +
                             (tree ? "uint tid [[thread_index_in_threadgroup]], " : "") + "uint lane [[thread_index_in_simdgroup]]";
    // Phase A of the lazy kernels: replay min(pr.len, 16) rows, then commit the state to BF16 once (stochastic rounding
    // seeded from the last row, as the decode recurrence does) and continue from the committed values.
    const std::string replay = !lazy ? std::string() : R"K(
    const uint n_pr = min(pr.len, 16u);
    if (n_pr > 0u) {
        uint sr_seed = 0u;
        for (uint t = 0u; t < n_pr; t++) {
            const float g = g_in[(ulong)t * HV + hv], beta = beta_in[(ulong)t * HV + hv];
            const float4 kv = *((const device float4*)(k_in + ((ulong)t * HK + hk) * DK + base_k));
            const float4 vv = *((const device float4*)(qkv_conv + (ulong)t * C + v_offset));
            if (t + 1u == n_pr) sr_seed = gr_sr_seed(g, beta, kv, vv);
            s0 *= g; s1 *= g; s2 *= g; s3 *= g;
            const float d0 = simd_sum(dot(s0, kv)), d1 = simd_sum(dot(s1, kv)), d2 = simd_sum(dot(s2, kv)), d3 = simd_sum(dot(s3, kv));
            s0 = fma(kv, float4((vv.x - d0) * beta), s0); s1 = fma(kv, float4((vv.y - d1) * beta), s1);
            s2 = fma(kv, float4((vv.z - d2) * beta), s2); s3 = fma(kv, float4((vv.w - d3) * beta), s3);
        }
        const uint row_seed = sr_seed ^ (((hv * 131u + dv0) * 257u + base_k) << 2u);
        const ushort4 c0 = gr_bf16x4_sr(s0, row_seed ^ 0u), c1 = gr_bf16x4_sr(s1, row_seed ^ 1u);
        const ushort4 c2 = gr_bf16x4_sr(s2, row_seed ^ 2u), c3 = gr_bf16x4_sr(s3, row_seed ^ 3u);
        *((device ushort4*)(state_io + st_base)) = c0;
        *((device ushort4*)(state_io + st_base + DK)) = c1;
        *((device ushort4*)(state_io + st_base + 2u * DK)) = c2;
        *((device ushort4*)(state_io + st_base + 3u * DK)) = c3;
        s0 = gr_bf16x4(c0); s1 = gr_bf16x4(c1); s2 = gr_bf16x4(c2); s3 = gr_bf16x4(c3);
    })K";
    const std::string step = rec_step("st_t", "t");
    std::string verify;
    if (!tree) {
        verify = F(R"K(
    for (uint t = 0u; t < p.M; t++) {   // verify rows 16..; the state is not written
        const uint st_t = 16u + t;
$
    })K",
                   step);
    } else {
        // The checkpoint slot of ld / sv, clamped to the stack (the one-slot stack has only slot 0).
        auto slot = [&](const char* v) { return (slots == 1) ? std::string("0u") : F("min(uint($), $u)", v, slots - 1); };
        verify = F(R"K(
    const uint n_m = min(p.M, 16u);
    for (uint t = 0u; t < n_m; t++) {   // tree nodes in DFS order; a node that does not follow its parent resumes a checkpoint
        const int ld = tp.gdn_load[t];
        if (ld >= 0) {
            const uint uld = $;
            s0 = gr_bf16x4(s_stack[uld][0][tid]); s1 = gr_bf16x4(s_stack[uld][1][tid]);
            s2 = gr_bf16x4(s_stack[uld][2][tid]); s3 = gr_bf16x4(s_stack[uld][3][tid]);
        }
        const uint st_t = $;
$
        const int sv = tp.gdn_save[t];
        if (sv >= 0) {
            const uint usv = $;
            s_stack[usv][0][tid] = gv_bf16x4_rne(s0); s_stack[usv][1][tid] = gv_bf16x4_rne(s1);
            s_stack[usv][2][tid] = gv_bf16x4_rne(s2); s_stack[usv][3][tid] = gv_bf16x4_rne(s3);
        }
    })K",
                   slot("ld"), lazy ? "16u + t" : "t", step, slot("sv"));
    }
    return F(R"K(kernel void $(const device float* q_in [[buffer(0)]], const device float* k_in [[buffer(1)]],
    const device float* qkv_conv [[buffer(2)]], const device float* g_in [[buffer(3)]], const device float* beta_in [[buffer(4)]],
    $) {
    constexpr uint HK = $u, HV = $u, DK = $u, DV = $u, GQ = $u, C = $u;$
    const uint dv0 = gid.y * 4u, hv = gid.z;
    if (dv0 >= DV || hv >= HV) return;
    const uint hk = hv / GQ, v_offset = 2u * HK * DK + hv * DV + dv0, base_k = lane * 4u;$
    const ulong st_base = ((ulong)hv * DV + dv0) * DK + base_k;
$$$
})K",
             name, args, s.Hk, s.Hv, s.Dk, s.Dv, s.Hv / s.Hk, s.C(), lazy ? "" : "\n    (void)state_out;",
             tree ? F("\n    threadgroup ushort4 s_stack[$][4][128];   // BF16 checkpoints, 4 KiB per slot; each thread uses its own entries", slots)
                  : std::string(),
             rec_state("    ", st, true), replay, verify);
}

std::string gdn_rec_hl(const std::string& name, const GdnRestShape& s, uint32_t slots) {
    check_layer(s, "gdn_rec_hl");
    check(slots == 4 || slots == 7, "gdn_rec_hl slots");
    const uint32_t tg_thr = (slots == 4) ? 128u : 64u;   // threadgroup (32, 4, 1) or (32, 2, 1)
    return F(R"K(// Heavy-light tree recurrence: hp.steps lists the nodes in DFS order with the state source of each (keep the registers,
// load a checkpoint slot, or reload the initial state for a further root) and whether to checkpoint after it. The
// state is read, not written.
kernel void $(const device float* q_in [[buffer(0)]], const device float* k_in [[buffer(1)]],
    const device float* qkv_conv [[buffer(2)]], const device float* g_in [[buffer(3)]], const device float* beta_in [[buffer(4)]],
    const device ushort* state_in [[buffer(5)]], device float* y_out [[buffer(6)]], constant GdnRecRt& p [[buffer(7)]],
    constant GdnHlRt& hp [[buffer(8)]], uint3 gid [[thread_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint HK = $u, HV = $u, DK = $u, DV = $u, GQ = $u, C = $u, SLOTS = $u;
    const uint dv0 = gid.y * 4u, hv = gid.z;
    if (dv0 >= DV || hv >= HV) return;
    const uint hk = hv / GQ, v_offset = 2u * HK * DK + hv * DV + dv0, base_k = lane * 4u;
    threadgroup ushort4 s_stack[SLOTS][4][$];   // BF16 checkpoints; each thread uses its own entries
    const ulong st_base = ((ulong)hv * DV + dv0) * DK + base_k;
$
    const uint n_steps = min(hp.num_steps, 192u);
    for (uint i = 0u; i < n_steps; ++i) {
        const GdnHlStep step = hp.steps[i];
        const uint fl = uint(step.flags);
        if ((fl & 1u) != 0u) {          // HL_FLAG_LOAD_STACK
            const uint ld = min(uint(step.src_slot), SLOTS - 1u);
            s0 = gr_bf16x4(s_stack[ld][0][tid]); s1 = gr_bf16x4(s_stack[ld][1][tid]);
            s2 = gr_bf16x4(s_stack[ld][2][tid]); s3 = gr_bf16x4(s_stack[ld][3][tid]);
        } else if ((fl & 16u) != 0u) {  // HL_FLAG_LOAD_BASE
$
        }
        const uint in_row = hp.input_base + uint(step.node_idx), out_row = uint(step.out_idx);
$
        if ((fl & 2u) != 0u) {          // HL_FLAG_SAVE_STACK
            const uint sv = min(uint(step.dst_slot), SLOTS - 1u);
            s_stack[sv][0][tid] = gv_bf16x4_rne(s0); s_stack[sv][1][tid] = gv_bf16x4_rne(s1);
            s_stack[sv][2][tid] = gv_bf16x4_rne(s2); s_stack[sv][3][tid] = gv_bf16x4_rne(s3);
        }
    }
})K",
             name, s.Hk, s.Hv, s.Dk, s.Dv, s.Hv / s.Hk, s.C(), slots, tg_thr, rec_state("    ", "state_in", true),
             rec_state("            ", "state_in", false), rec_step("in_row", "out_row"));
}

// ------------------------------------------------------------------------------------------------ Tree-WY, <= 64 nodes
std::string gdn_wy64_factor(const std::string& name, const GdnRestShape& s) {
    check_layer(s, "gdn_wy64_factor");
    // One 64 x 16 strip of T diag(scale) X per step: X rows scaled into sStrip, times the lower block row of T.
    auto strip = [](const char* out, const char* dim, const char* sc, const char* src, const char* off) {
        return F(R"K(    device float* $_base = $_out + (ulong)hv * (64ul * $);
    for (uint d0 = 0u; d0 < $; d0 += 16u) {
        const float sc = (ld_row < n_m) ? ($) : 0.0f;
        const ulong xoff = $ + d0 + ld_c0;
        #pragma clang loop unroll(full)
        for (uint d = 0u; d < 8u; ++d) sStrip[ld_row * 16u + ld_c0 + d] = (ld_row < n_m) ? (sc * $[xoff + d]) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 a01 = a00, a10 = a00, a11 = a00;
        for (uint bc = 0u; bc <= sg; ++bc) {
            const threadgroup float* Tblk = sBlk + (blk_row_base + bc) * 256u;
            const threadgroup float* Sblk = sStrip + (bc * 16u) * 16u;
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < 16u; k += 8u) {
                simdgroup_float8x8 t0, t1, x0, x1;
                simdgroup_load(t0, Tblk + 0u * 16u + k, 16u);
                simdgroup_load(t1, Tblk + 8u * 16u + k, 16u);
                simdgroup_load(x0, Sblk + k * 16u + 0u, 16u);
                simdgroup_load(x1, Sblk + k * 16u + 8u, 16u);
                simdgroup_multiply_accumulate(a00, t0, x0, a00);
                simdgroup_multiply_accumulate(a01, t0, x1, a01);
                simdgroup_multiply_accumulate(a10, t1, x0, a10);
                simdgroup_multiply_accumulate(a11, t1, x1, a11);
            }
        }
        const uint r0 = sg * 16u + fm, r1 = r0 + 8u, c0 = d0 + fn, c1 = c0 + 8u;
        *(device float2*)($_base + (ulong)r0 * $ + c0) = float2(a00.thread_elements()[0], a00.thread_elements()[1]);
        *(device float2*)($_base + (ulong)r1 * $ + c0) = float2(a10.thread_elements()[0], a10.thread_elements()[1]);
        *(device float2*)($_base + (ulong)r0 * $ + c1) = float2(a01.thread_elements()[0], a01.thread_elements()[1]);
        *(device float2*)($_base + (ulong)r1 * $ + c1) = float2(a11.thread_elements()[0], a11.thread_elements()[1]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    })K",
                 out, out, dim, dim, sc, off, src, out, dim, out, dim, out, dim, out, dim);
    };
    return F(R"K(// Tree-WY factors of one value head over a WideDag::mask64 tree of n_m <= 64 nodes, FP32: gamma (log decay from the
// root, per epoch), T = (I + strictly-lower(beta Gamma (*) K K^T))^-1, W = T diag(beta decay) K, Utilde = T diag(beta) V,
// and the masked M = Gamma (*) Q K^T.
kernel void $(const device float* q_in [[buffer(0)]], const device float* k_in [[buffer(1)]],
    const device float* v_in [[buffer(2)]], const device float* g_in [[buffer(3)]], const device float* beta_in [[buffer(4)]],
    device float* W_out [[buffer(5)]], device float* U_out [[buffer(6)]], device float* M_out [[buffer(7)]],
    device float2* gamma_out [[buffer(8)]], device float* decay_out [[buffer(9)]], constant GdnTreeWy64Rt& p [[buffer(10)]],
    uint hv [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint HK = $u, HV = $u, DK = $u, DV = $u, GQ = $u;
    const uint n_m = min(p.M, 64u);
    if (hv >= HV || n_m == 0u) return;
    const uint hk = hv / GQ;
    threadgroup float sBuf[3584];
    threadgroup float sGamma[64];
    threadgroup float sBeta[64];
    threadgroup float sDecayInit[64];
    threadgroup uint sEpoch[64];
    $
    const uint ld_row = tid >> 1, ld_c0 = (tid & 1u) * 8u;
    const uint max_c8 = (sg + 1u) * 2u, blk_row_base = (sg * (sg + 1u)) >> 1;
    threadgroup float* sBlk = sBuf;                // 10 lower 16x16 blocks of I + A, then of T
    threadgroup float* sTmp = sBuf + 10u * 256u;   // inversion scratch, then the 64 x 16 strips
    threadgroup float* sStrip = sTmp;
    if (tid == 0u) {   // (gamma, epoch, decay) of each node from its parent's; g <= 1e-30 starts an epoch
        device float* di_out = decay_out + (ulong)hv * 64ul;
        for (uint i = 0u; i < 64u; ++i) {
            if (i < n_m) {
                const ulong gi = (ulong)(p.slot_base + i) * HV + hv;
                const float g = g_in[gi];
                sBeta[i] = beta_in[gi];
                const int par = int(p.parent[i]);
                const uint par_ep = (par >= 0 && uint(par) < i) ? sEpoch[uint(par)] : 0u;
                const float par_gm = (par >= 0 && uint(par) < i) ? sGamma[uint(par)] : 0.0f;
                if (g > 1e-30f) { sEpoch[i] = par_ep; sGamma[i] = par_gm + log(g); }
                else { sEpoch[i] = par_ep + 1u; sGamma[i] = 0.0f; }
                const float di = (sEpoch[i] == 0u) ? exp(sGamma[i]) : 0.0f;
                sDecayInit[i] = di;
                di_out[i] = di;
                gamma_out[(ulong)(p.out_base + i) * HV + hv] = float2(sGamma[i], as_type<float>(sEpoch[i]));
            } else {
                sBeta[i] = 0.0f; sEpoch[i] = 0u; sGamma[i] = 0.0f; sDecayInit[i] = 0.0f; di_out[i] = 0.0f;
            }
        }
    }
    {   // GK = K K^T and GQK = Q K^T over the lower block triangle (16 rows per simdgroup), FP32
        simdgroup_float8x8 GK[2][8], GQK[2][8];
        #pragma clang loop unroll(full)
        for (uint r8 = 0u; r8 < 2u; ++r8) {
            #pragma clang loop unroll(full)
            for (uint c8 = 0u; c8 < 8u; ++c8) {
                GK[r8][c8] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                GQK[r8][c8] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
        threadgroup float* sKf = sBuf;              // [64][20]
        threadgroup float* sQf = sBuf + 64u * 20u;
        for (uint dk0 = 0u; dk0 < DK; dk0 += 16u) {
            if (ld_row < n_m) {
                const ulong off = ((ulong)(p.slot_base + ld_row) * HK + hk) * DK + dk0 + ld_c0;
                #pragma clang loop unroll(full)
                for (uint d = 0u; d < 8u; ++d) { sKf[ld_row * 20u + ld_c0 + d] = k_in[off + d]; sQf[ld_row * 20u + ld_c0 + d] = q_in[off + d]; }
            } else {
                #pragma clang loop unroll(full)
                for (uint d = 0u; d < 8u; ++d) { sKf[ld_row * 20u + ld_c0 + d] = 0.0f; sQf[ld_row * 20u + ld_c0 + d] = 0.0f; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < 16u; kk += 8u) {
                simdgroup_float8x8 ka0, ka1, qa0, qa1;
                simdgroup_load(ka0, sKf + (sg * 16u + 0u) * 20u + kk, 20u);
                simdgroup_load(ka1, sKf + (sg * 16u + 8u) * 20u + kk, 20u);
                simdgroup_load(qa0, sQf + (sg * 16u + 0u) * 20u + kk, 20u);
                simdgroup_load(qa1, sQf + (sg * 16u + 8u) * 20u + kk, 20u);
                #pragma clang loop unroll(full)
                for (uint c8 = 0u; c8 < 8u; ++c8) {
                    if (c8 < max_c8) {
                        simdgroup_float8x8 kb;
                        simdgroup_load(kb, sKf + (c8 * 8u) * 20u + kk, 20u, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(GK[0][c8], ka0, kb, GK[0][c8]);
                        simdgroup_multiply_accumulate(GK[1][c8], ka1, kb, GK[1][c8]);
                        simdgroup_multiply_accumulate(GQK[0][c8], qa0, kb, GQK[0][c8]);
                        simdgroup_multiply_accumulate(GQK[1][c8], qa1, kb, GQK[1][c8]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        device float* m_base = M_out + (ulong)hv * 4096ul;   // M = Gamma (*) Q K^T; I + A with A = strictly-lower(beta Gamma (*) K K^T)
        #pragma clang loop unroll(full)
        for (uint r8 = 0u; r8 < 2u; ++r8) {
            const uint i = sg * 16u + r8 * 8u + fm;
            const float gi = sGamma[i];
            const uint ei = sEpoch[i];
            const float bi = sBeta[i];
            const bool i_ok = (i < n_m);
            const ulong msk_i = i_ok ? p.mask64[i] : 0ul;
            #pragma clang loop unroll(full)
            for (uint c8 = 0u; c8 < 8u; ++c8) {
                const uint j0 = c8 * 8u + fn, j1 = j0 + 1u;
                if (c8 < max_c8) {
                    const float gk0 = GK[r8][c8].thread_elements()[0], gk1 = GK[r8][c8].thread_elements()[1];
                    const float gqk0 = GQK[r8][c8].thread_elements()[0], gqk1 = GQK[r8][c8].thread_elements()[1];
                    const bool anc0 = i_ok && (j0 < n_m) && (((msk_i >> j0) & 1ul) != 0ul);
                    const bool anc1 = i_ok && (j1 < n_m) && (((msk_i >> j1) & 1ul) != 0ul);
                    const float gam0 = (anc0 && ei == sEpoch[j0]) ? exp(gi - sGamma[j0]) : 0.0f;
                    const float gam1 = (anc1 && ei == sEpoch[j1]) ? exp(gi - sGamma[j1]) : 0.0f;
                    *(device float2*)(m_base + (ulong)i * 64ul + j0) = float2(gam0 * gqk0, gam1 * gqk1);
                    threadgroup float* dst_b = sBlk + (blk_row_base + (c8 >> 1)) * 256u + (r8 * 8u + fm) * 16u + (c8 & 1u) * 8u + fn;
                    dst_b[0] = (j0 < i) ? (bi * gam0 * gk0) : ((j0 == i) ? 1.0f : 0.0f);
                    dst_b[1] = (j1 < i) ? (bi * gam1 * gk1) : ((j1 == i) ? 1.0f : 0.0f);
                } else {
                    *(device float2*)(m_base + (ulong)i * 64ul + j0) = float2(0.0f, 0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    gr_wy_invert64(sBlk, sTmp, sg, lane);   // sBlk <- T = (I + A)^-1
$
$
})K",
             name, s.Hk, s.Hv, s.Dk, s.Dv, s.Hv / s.Hk, kSimdFrag,
             strip("W", "DK", "sBeta[ld_row] * sDecayInit[ld_row]", "k_in", "((ulong)(p.slot_base + ld_row) * HK + hk) * DK"),
             strip("U", "DV", "sBeta[ld_row]", "v_in", "(ulong)(p.slot_base + ld_row) * p.v_stride + ((ulong)p.v_offset + (ulong)hv * DV)"));
}

std::string gdn_wy64_verify(const std::string& name, const GdnRestShape& s) {
    check_layer(s, "gdn_wy64_verify");
    return F(R"K(// Tree-WY verify over <= 64 nodes, 32 value rows per threadgroup, from the factors: U^T = Utilde^T - S0 W^T (u_out, for
// the rank-L commit), Y^T = (S0 Q^T) diag(decay) + U^T M^T. The BF16 state is read, not written.
kernel void $(const device float* q_in [[buffer(0)]], const device float* W_in [[buffer(1)]],
    const device float* U_in [[buffer(2)]], const device float* M_in [[buffer(3)]], const device float* decay_in [[buffer(4)]],
    const device ushort* state_in [[buffer(5)]], device float* y_out [[buffer(6)]], device float* u_out [[buffer(7)]],
    constant GdnTreeWy64Rt& p [[buffer(8)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint HK = $u, HV = $u, DK = $u, DV = $u, GQ = $u, NJ = DK / 8u, NSL = DK / 32u;
    const uint dv_tg = tgid.x * 32u, hv = tgid.y, n_m = min(p.M, 64u);
    if (dv_tg >= DV || hv >= HV || n_m == 0u) return;
    const uint hk = hv / GQ;
    $
    const uint dv_r = dv_tg + sg * 8u + fm;
    threadgroup float sBuf[32u * 68u];   // operands transposed as [32][68]
    threadgroup float sDec[64];
    if (tid < 64u) sDec[tid] = decay_in[(ulong)hv * 64ul + tid];
    simdgroup_float8x8 S_reg[NJ];   // this simdgroup's 8 x Dk slice of the state
    const ulong st_row = ((ulong)hv * DV + dv_r) * DK;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < NJ; ++j) {
        const ushort2 b2 = *(const device ushort2*)(state_in + st_row + j * 8u + fn);
        S_reg[j].thread_elements()[0] = bf16f(b2.x);
        S_reg[j].thread_elements()[1] = bf16f(b2.y);
    }
    const uint ld_row = tid >> 1, ld_c16 = (tid & 1u) * 16u;
    threadgroup float* tr_dst = sBuf + ld_c16 * 68u + ld_row;
    // 1. SW = S W^T. The run-time guard (always true: p.Dk == DK) is the hand-written kernel's; see gdn_wy_recurrence.
    simdgroup_float8x8 U_reg[8];
    #pragma clang loop unroll(full)
    for (uint tb = 0u; tb < 8u; ++tb) U_reg[tb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const device float* w_base = W_in + (ulong)hv * (64ul * DK);
    #pragma clang loop unroll(full)
    for (uint sl = 0u; sl < NSL; ++sl) if (sl * 32u < p.Dk) {
        const device float4* w4 = (const device float4*)(w_base + (ulong)ld_row * DK + sl * 32u + ld_c16);
        gr_tr16(tr_dst, w4[0], w4[1], w4[2], w4[3]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint kb = 0u; kb < 4u; ++kb) {
            #pragma clang loop unroll(full)
            for (uint tb = 0u; tb < 8u; ++tb) {
                simdgroup_float8x8 w_t;
                simdgroup_load(w_t, sBuf + (kb * 8u) * 68u + tb * 8u, 68u);
                simdgroup_multiply_accumulate(U_reg[tb], S_reg[sl * 4u + kb], w_t, U_reg[tb]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // 2. U^T = Utilde^T - SW, written to u_out
    {
        const device float4* u4 = (const device float4*)(U_in + (ulong)hv * (64ul * DV) + (ulong)ld_row * DV + dv_tg + ld_c16);
        gr_tr16(tr_dst, u4[0], u4[1], u4[2], u4[3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint tb = 0u; tb < 8u; ++tb) {
        simdgroup_float8x8 ut_f;
        simdgroup_load(ut_f, sBuf + (sg * 8u) * 68u + tb * 8u, 68u);
        const float u0 = ut_f.thread_elements()[0] - U_reg[tb].thread_elements()[0];
        const float u1 = ut_f.thread_elements()[1] - U_reg[tb].thread_elements()[1];
        U_reg[tb].thread_elements()[0] = u0;
        U_reg[tb].thread_elements()[1] = u1;
        const uint t0 = tb * 8u + fn, t1 = t0 + 1u;
        if (t0 < n_m) u_out[((ulong)(p.out_base + t0) * HV + hv) * DV + dv_r] = u0;
        if (t1 < n_m) u_out[((ulong)(p.out_base + t1) * HV + hv) * DV + dv_r] = u1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // 3. Y^T = (S Q^T) diag(decay)
    simdgroup_float8x8 Y_reg[8];
    #pragma clang loop unroll(full)
    for (uint tb = 0u; tb < 8u; ++tb) Y_reg[tb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma clang loop unroll(full)
    for (uint sl = 0u; sl < NSL; ++sl) if (sl * 32u < p.Dk) {
        if (ld_row < n_m) {
            const device float4* q4 = (const device float4*)(q_in + ((ulong)(p.slot_base + ld_row) * HK + hk) * DK + sl * 32u + ld_c16);
            gr_tr16(tr_dst, q4[0], q4[1], q4[2], q4[3]);
        } else {
            gr_tr16(tr_dst, float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint kb = 0u; kb < 4u; ++kb) {
            #pragma clang loop unroll(full)
            for (uint tb = 0u; tb < 8u; ++tb) {
                simdgroup_float8x8 q_t;
                simdgroup_load(q_t, sBuf + (kb * 8u) * 68u + tb * 8u, 68u);
                simdgroup_multiply_accumulate(Y_reg[tb], S_reg[sl * 4u + kb], q_t, Y_reg[tb]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (uint tb = 0u; tb < 8u; ++tb) {
        Y_reg[tb].thread_elements()[0] *= sDec[tb * 8u + fn];
        Y_reg[tb].thread_elements()[1] *= sDec[tb * 8u + fn + 1u];
    }
    // 4. Y^T += U^T M^T (M is lower triangular: node blocks jb <= tb), columns 0..31 then rows 32..63 of columns 32..63
    const device float* m_base = M_in + (ulong)hv * 4096ul;
    {
        const device float4* m4 = (const device float4*)(m_base + (ulong)ld_row * 64ul + ld_c16);
        gr_tr16(tr_dst, m4[0], m4[1], m4[2], m4[3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint jb = 0u; jb < 4u; ++jb) {
        #pragma clang loop unroll(full)
        for (uint tb = jb; tb < 8u; ++tb) {
            simdgroup_float8x8 m_t;
            simdgroup_load(m_t, sBuf + (jb * 8u) * 68u + tb * 8u, 68u);
            simdgroup_multiply_accumulate(Y_reg[tb], U_reg[jb], m_t, Y_reg[tb]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ld_row >= 32u) {
        const device float4* m4 = (const device float4*)(m_base + (ulong)ld_row * 64ul + 32u + ld_c16);
        gr_tr16(tr_dst, m4[0], m4[1], m4[2], m4[3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint jb = 0u; jb < 4u; ++jb) {
        #pragma clang loop unroll(full)
        for (uint tb = 4u + jb; tb < 8u; ++tb) {
            simdgroup_float8x8 m_t;
            simdgroup_load(m_t, sBuf + (jb * 8u) * 68u + tb * 8u, 68u);
            simdgroup_multiply_accumulate(Y_reg[tb], U_reg[4u + jb], m_t, Y_reg[tb]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint tb = 0u; tb < 8u; ++tb) {
        const uint t0 = tb * 8u + fn, t1 = t0 + 1u;
        if (t0 < n_m) y_out[((ulong)(p.out_base + t0) * HV + hv) * DV + dv_r] = Y_reg[tb].thread_elements()[0];
        if (t1 < n_m) y_out[((ulong)(p.out_base + t1) * HV + hv) * DV + dv_r] = Y_reg[tb].thread_elements()[1];
    }
})K",
             name, s.Hk, s.Hv, s.Dk, s.Dv, s.Hv / s.Hk, kSimdFrag);
}

// ------------------------------------------------------------------------------------------------ library
std::string gdn_var_name(int role, const GdnRestShape& s) {
    static const char* base[GV_COUNT] = {"g_gdn_dec_prework", "g_gdn_tree_prework", "g_gdn_tree_prework_wide", "g_gdn_replay",
                                          "g_gdn_replay_wide", "g_gdn_lazy_prework", "g_gdn_lazy_rec", "g_gdn_lazy_tree_rec_s1",
                                          "g_gdn_lazy_tree_rec_s2", "g_gdn_lazy_tree_rec_s4", "g_gdn_tree_rec", "g_gdn_tree_wy_verify8",
                                          "g_gdn_tree_wy64_factor", "g_gdn_tree_wy64_verify", "g_gdn_tree_rec_hl_s4",
                                          "g_gdn_tree_rec_hl_s7"};
    check(role >= 0 && role < GV_COUNT, "gdn_var_name role");
    return std::string(base[role]) + "_" + tag(s);
}

bool gdn_var_supported(const GdnRestShape& s, std::string* why_not) {
    if (gdn_rest_supported(s)) return true;
    if (why_not != nullptr)
        *why_not = F("GDN variant templates need Hv % Hk == 0, Dk == 128, Dv a multiple of 32 up to 128 and conv width 4 "
                     "(Hk=$ Hv=$ Dk=$ Dv=$ KC=$)",
                     s.Hk, s.Hv, s.Dk, s.Dv, s.KC);
    return false;
}

Library gdn_var_library(const GdnRestShape& s, bool with_prelude, std::string* why_not) {
    if (!gdn_var_supported(s, why_not)) return {};
    const GdnShape g{0u, s.Hk, s.Hv, s.Dk, s.Dv};
    std::vector<std::pair<int, std::string>> ks;
    auto put = [&](int role, std::string code) { ks.emplace_back(role, std::move(code)); };
    put(GV_PREWORK_DEC, gdn_prework_dec(gdn_var_name(GV_PREWORK_DEC, s), s));
    put(GV_PREWORK_TREE, gdn_prework_tree(gdn_var_name(GV_PREWORK_TREE, s), s, false));
    put(GV_PREWORK_TREE_WIDE, gdn_prework_tree(gdn_var_name(GV_PREWORK_TREE_WIDE, s), s, true));
    put(GV_REPLAY, gdn_replay(gdn_var_name(GV_REPLAY, s), s, false));
    put(GV_REPLAY_WIDE, gdn_replay(gdn_var_name(GV_REPLAY_WIDE, s), s, true));
    put(GV_PREWORK_LAZY, gdn_prework_lazy(gdn_var_name(GV_PREWORK_LAZY, s), s));
    put(GV_REC_LAZY, gdn_rec_var(gdn_var_name(GV_REC_LAZY, s), s, 0, true));
    put(GV_REC_TREE_LAZY_S1, gdn_rec_var(gdn_var_name(GV_REC_TREE_LAZY_S1, s), s, 1, true));
    put(GV_REC_TREE_LAZY_S2, gdn_rec_var(gdn_var_name(GV_REC_TREE_LAZY_S2, s), s, 2, true));
    put(GV_REC_TREE_LAZY_S4, gdn_rec_var(gdn_var_name(GV_REC_TREE_LAZY_S4, s), s, 4, true));
    put(GV_REC_TREE, gdn_rec_var(gdn_var_name(GV_REC_TREE, s), s, 4, false));
    put(GV_VERIFY8, tree_wy_verify(gdn_var_name(GV_VERIFY8, s), g));
    put(GV_WY64_FACTOR, gdn_wy64_factor(gdn_var_name(GV_WY64_FACTOR, s), s));
    put(GV_WY64_VERIFY, gdn_wy64_verify(gdn_var_name(GV_WY64_VERIFY, s), s));
    put(GV_REC_TREE_HL_S4, gdn_rec_hl(gdn_var_name(GV_REC_TREE_HL_S4, s), s, 4));
    put(GV_REC_TREE_HL_S7, gdn_rec_hl(gdn_var_name(GV_REC_TREE_HL_S7, s), s, 7));
    Library out;
    std::vector<std::string> parts;
    if (with_prelude) {
        parts.push_back(prelude());
        parts.push_back(gdn_rest_helpers());
    }
    parts.push_back(gdn_structs());
    parts.push_back(gdn_var_helpers());
    for (auto& [role, code] : ks) {
        parts.push_back(std::move(code));
        out.kernels.push_back(gdn_var_name(role, s));
    }
    out.source = join(parts, "\n\n") + "\n";
    return out;
}

}  // namespace kgen
