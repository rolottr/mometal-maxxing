// Kernel generator, 1-row decode library. See kgen_d1.hpp.
#include "kgen_d1.hpp"
#include "kgen_util.hpp"

#include <set>
#include <vector>

namespace kgen {
using namespace kgen::util;

Library d1_library(const GdnShape& g, const AttnShapes& a, std::string* why_not) {
    // The templates' shape constraints, checked up front so an unsupported model keeps the hand-written path.
    const uint32_t H = g.hidden;
    const char* bad = nullptr;
    if (H == 0 || g.Hk == 0 || g.Hv == 0 || a.Hq == 0 || a.Hkv == 0 || a.vocab == 0) bad = "zero shape";
    else if (a.hidden != H) bad = "recurrent and attention layers have different hidden sizes";
    else if (g.Dk != 128 || g.Dv != 128) bad = "recurrent heads need Dk == Dv == 128";
    else if (g.Hv % g.Hk != 0) bad = "value heads must be a multiple of key heads";
    else if (g.Hv % 8 != 0) bad = "value heads must be a multiple of 8 (a/b projection)";
    else if (a.D != 256) bad = "attention needs head_dim 256";
    else if (a.Hq % a.Hkv != 0) bad = "query heads must be a multiple of KV heads";
    else if (H % 64 != 0) bad = "hidden size must be a multiple of 64";
    else if (H > 8192) bad = "hidden size above 8192 (one-row reduce)";
    else if (a.vocab % 8 != 0) bad = "vocabulary size must be a multiple of 8";
    if (bad != nullptr) {
        if (why_not != nullptr) *why_not = bad;
        return {};
    }
    const uint32_t Z = g.Hv * g.Dv, SK = 2, NQ8 = 1;
    // The recurrent structs already define TreeParams (the same layout); the attention copy gets its own name.
    std::string att = attn_structs();
    replace_once(att, "struct TreeParams {", "struct TreeParams_att {");
    Library out;
    std::vector<std::string> parts = {prelude(), gemv_helpers(), gdn_structs(), att};
    std::set<std::string> seen;
    auto add = [&](const std::string& name, std::string code) {
        if (!seen.insert(name).second) return;   // two projections with the same output count share one kernel
        parts.push_back(std::move(code));
        out.kernels.push_back(name);
    };
    for (uint32_t N : {g.C(), Z, 2 * a.Hq * a.D, a.Hkv * a.D}) {   // qkv, z, q (with gate), k and v
        const std::string n = F("g_d1_store_n$", N);
        add(n, gemv1(n, N, H, 1, 1, "store"));
    }
    GemmQ4 ab;   // a and b, Hv outputs each; rows at or past QmmParams.M are neither read nor written
    ab.name = "g_d1_ab"; ab.M = 8; ab.K = H; ab.NW = 1; ab.TN = 1; ab.KS = 4; ab.SK = 1; ab.epi = "store"; ab.aligned = false;
    ab.segs = {g.Hv, g.Hv}; ab.red_sum = "direct"; ab.row_guard = 9;
    add(ab.name, gemm_q4(ab));
    std::string n = F("g_d1_part_n$_k$_sk$", H, Z, SK);
    add(n, gemv1(n, H, Z, 1, SK, "partial"));
    n = F("g_d1_reduce_norm_n$_sk$", H, SK);
    add(n, reduce1_norm(n, H, SK, 1024));
    add("g_d1_lmhead_max", gemv1("g_d1_lmhead_max", a.vocab, H, 1, 1, "argmax"));
    add("g_d1_argmax2", argmax2("g_d1_argmax2"));
    add("g_d1_prework", prework_linear("g_d1_prework", g));
    add("g_d1_recurrence", recurrence_seq("g_d1_recurrence", g));
    add("g_d1_gnorm", gated_norm("g_d1_gnorm", g));
    n = F("g_d1_attn_bq$", 8 * NQ8);
    add(n, attn_bq(n, a.D, a.Hq / a.Hkv, NQ8));
    out.source = join(parts, "\n\n") + "\n";
    return out;
}

}  // namespace kgen
