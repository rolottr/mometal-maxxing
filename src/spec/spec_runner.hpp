#pragma once

// Shared pure-C++20 speculative decoding runner utilities:
// - SuffixStreamState: zero-GPU multi-round suffix continuation stream
// - Lossless linear acceptance helpers for greedy & sampled (PLD/MTP) verification
// Shared by Qwen4Model and Qwen38Model so exact EOS / bonus / rollback semantics stay in lockstep.

#include "../core/sampler.hpp"
#include "../core/suffix_cache.hpp"
#include "dyn_horizon.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace mi::spec {

struct LinearVerifyOutcome {
    int  accepted = 0;
    bool hit_eos  = false;
};

inline bool is_eos_id(int tok, const std::vector<int>& eos_ids) noexcept {
    return std::find(eos_ids.begin(), eos_ids.end(), tok) != eos_ids.end();
}

// Greedy linear verification over k draft tokens in `verify_tokens[1..k]` against GPU `argmax_ids[0..k]`.
// Appends accepted tokens plus bonus/correction token into `out_tokens` (stopping on accepted EOS).
inline LinearVerifyOutcome verify_greedy_linear(
    int k,
    const int* verify_tokens,
    const uint32_t* argmax_ids,
    const std::vector<int>& eos_ids,
    std::vector<int>& out_tokens)
{
    LinearVerifyOutcome out{};
    bool stopped = false;
    for (int j = 0; j < k; ++j) {
        const int tok = static_cast<int>(argmax_ids[j]);
        out_tokens.push_back(tok);
        if (verify_tokens[j + 1] != tok) {
            stopped = true;
            break;
        }
        if (is_eos_id(tok, eos_ids)) {
            out.hit_eos = true;
            stopped = true;
            break;
        }
        ++out.accepted;
    }
    if (!stopped) {
        const int bonus = static_cast<int>(argmax_ids[k]);
        out_tokens.push_back(bonus);
        if (is_eos_id(bonus, eos_ids)) out.hit_eos = true;
    }
    return out;
}

// Lossless sampled verification for deterministic drafts (PLD / MTP) using GPU-compacted candidates
// with lazy fallback to full logits via `lazy_row_logits(row_idx)`.
template <typename LazyLogitsFn>
inline LinearVerifyOutcome verify_sampled_deterministic_linear(
    int k,
    const int* verify_tokens,
    Sampler& sampler,
    const LogitCand* all_cands,
    const uint32_t* cand_cnts,
    uint32_t max_cands,
    int vocab_size,
    LazyLogitsFn&& lazy_row_logits,
    const std::vector<int>& eos_ids,
    std::vector<int>& out_tokens)
{
    LinearVerifyOutcome out{};
    bool stopped = false;
    for (; out.accepted < k; ++out.accepted) {
        const int d = verify_tokens[out.accepted + 1];
        bool ok = false;
        const LogitCand* gc = all_cands ? (all_cands + static_cast<size_t>(out.accepted) * max_cands) : nullptr;
        const uint32_t cnt = cand_cnts ? cand_cnts[out.accepted] : 0u;
        const int t = sampler.sample_or_accept_draft_dist(
            gc, cnt, all_cands ? max_cands : 0u, lazy_row_logits(out.accepted), vocab_size, d, nullptr, ok);
        out_tokens.push_back(t);
        if (!ok) {
            if (is_eos_id(t, eos_ids)) out.hit_eos = true;
            stopped = true;
            break;
        }
        if (is_eos_id(d, eos_ids)) {
            out.hit_eos = true;
            stopped = true;
            break;
        }
        sampler.observe(d);
    }
    if (!stopped) {
        const LogitCand* gc = all_cands ? (all_cands + static_cast<size_t>(k) * max_cands) : nullptr;
        const uint32_t cnt = cand_cnts ? cand_cnts[k] : 0u;
        const int bonus = gc
            ? sampler.sample_from_cands(gc, cnt, max_cands, lazy_row_logits(k), vocab_size)
            : sampler.sample(lazy_row_logits(k), vocab_size);
        out_tokens.push_back(bonus);
        if (is_eos_id(bonus, eos_ids)) out.hit_eos = true;
    }
    return out;
}

// Multi-round suffix continuation stream state (shared between Qwen4 and Qwen3.8).
struct SuffixStreamState {
    int buf[SuffixBranch::MAX_CONT] = {};
    int pos = 0;
    int len = 0;
    int expect_anchor = -1;

    void reset() noexcept {
        pos = 0;
        len = 0;
        expect_anchor = -1;
    }

    // Attempts to populate up to `max_k` draft tokens from an active suffix continuation matching `anchor_token`.
    // Returns number of draft tokens written to `out_drafts[0..n-1]` (0 on miss).
    int try_continue(int anchor_token, int max_k, int* out_drafts) const noexcept {
        if (expect_anchor != anchor_token || pos >= len || max_k <= 0 || out_drafts == nullptr) return 0;
        const int avail = std::min(len - pos, max_k);
        for (int j = 0; j < avail; ++j) out_drafts[j] = buf[pos + j];
        return avail;
    }

    // Loads a fresh suffix match continuation; copies `cont[0..cont_len-1]` into `buf`.
    void load(const int* cont, int cont_len) noexcept {
        const int n = std::clamp(cont_len, 0, static_cast<int>(SuffixBranch::MAX_CONT));
        for (int i = 0; i < n; ++i) buf[i] = cont[i];
        pos = 0;
        len = n;
        expect_anchor = -1;
    }

    // Advances stream after a verify round of `k` drafts with `accepted` matches and `bonus_tok`.
    void advance_after_round(bool from_stream, int k, int accepted, bool hit_eos,
                             int bonus_tok, const std::vector<int>& eos_ids) noexcept {
        if (from_stream && accepted == k && !hit_eos && !is_eos_id(bonus_tok, eos_ids) &&
            (pos + k) < len && bonus_tok == buf[pos + k]) {
            pos += k + 1;
            expect_anchor = bonus_tok;
        } else {
            reset();
        }
    }
};

// ContextCopy V2 diff-aware cursor & fast 3-gram re-anchor policy (pure C++20, unit-testable).
// Preserves the source cursor across multi-hunk edit rejections for up to `kMaxStaleSteps` rounds and
// re-anchors on a 3-gram (`min_match = 3, min_cont = 3`) inside `[cursor - kLookback, cursor + kLookahead]`,
// while keeping strict `min_match = 8, min_cont = 5` outside the cursor window to prevent false positives.
struct ContextCopyV2Policy {
    static constexpr int     kMaxStaleSteps = 24;
    static constexpr int32_t kLookback      = 4;
    static constexpr int32_t kLookahead     = 96;
    static constexpr int     kNearMinMatch  = 3;
    static constexpr int     kNearMinCont   = 3;
    static constexpr int     kColdMinMatch  = 8;
    static constexpr int     kColdMinCont   = 5;
    static constexpr int     kMaxPldK       = 31; // fused M <= 32 ContextCopy V2 verify

    // Bayes-optimal PLD verify length k in [1, min(avail, max_k_cap)] against measured M=1..32 cost curve.
    // Automatically takes k up to 31 (M=32) on confirmed/long copy runs where M/T_verify(M) peaks,
    // while keeping short windows compact on unconfirmed re-anchors.
    static int choose_pld_cap(int avail, bool is_greedy, bool was_stream_cont, int streak,
                              bool cur_near, int match_len, const DynHorizon& dyn,
                              int max_k_cap = kMaxPldK) noexcept {
        const int lim = std::min({avail, kMaxPldK, std::max(1, max_k_cap)});
        if (lim <= 7) return std::max(lim, 0);
        const float p_copy = is_greedy
            ? ((was_stream_cont || streak >= 1) ? 0.985f : (((cur_near && match_len >= 6) || match_len >= 12) ? 0.97f : 0.90f))
            : ((was_stream_cont || streak >= 1) ? 0.965f : (((cur_near && match_len >= 6) || match_len >= 12) ? 0.94f : 0.88f));
        float S = 1.0f;
        float exp_tok = 1.0f;
        int best_k = 1;
        float best_rate = -1.0f;
        for (int k = 1; k <= lim; ++k) {
            S *= p_copy;
            exp_tok += S;
            const float rate = exp_tok / dyn.scale_m32(k + 1);
            if (rate > best_rate) {
                best_rate = rate;
                best_k = k;
            }
        }
        return best_k;
    }

    static bool is_pos_near(int32_t pos, bool from_sess, int32_t cursor, bool cursor_from_sess, int stale_steps) noexcept {
        return cursor >= 0 && stale_steps <= kMaxStaleSteps && from_sess == cursor_from_sess &&
               pos >= cursor - kLookback && pos <= cursor + kLookahead;
    }

    static bool accept_lookup(const SuffixResult& sr, int32_t cursor, bool cursor_from_sess,
                              int stale_steps, bool* out_cur_near = nullptr) noexcept {
        if (sr.n_branches < 1) {
            if (out_cur_near) *out_cur_near = false;
            return false;
        }
        const SuffixBranch& top = sr.b[0];
        const bool cur_near = is_pos_near(top.best_pos, top.from_session, cursor, cursor_from_sess, stale_steps);
        if (out_cur_near) *out_cur_near = cur_near;
        const bool b1_near = (sr.n_branches >= 2) &&
                             is_pos_near(sr.b[1].best_pos, sr.b[1].from_session, cursor, cursor_from_sess, stale_steps);
        const bool unambiguous = (sr.n_branches == 1) ||
                                 (cur_near && (!b1_near || top.match_len >= sr.b[1].match_len + 2)) ||
                                 (top.match_len >= 6 && top.match_len >= sr.b[1].match_len + 2);
        const int min_match = cur_near ? kNearMinMatch : kColdMinMatch;
        const int min_cont  = cur_near ? kNearMinCont  : kColdMinCont;
        return unambiguous && top.match_len >= min_match && top.cont_len >= min_cont;
    }

    static void update_after_round(bool used_pld, bool was_stream_cont, int k, int accepted,
                                   int32_t prev_cursor, bool prev_from_sess, int prev_stale,
                                   int32_t& cursor, bool& cursor_from_sess, int& streak, int& stale_steps) noexcept {
        if (used_pld) {
            if (accepted > 0) {
                if (cursor >= 0) {
                    cursor += static_cast<int32_t>(accepted + 1);
                    stale_steps = 0;
                }
                if (accepted == k) streak = std::min(streak + 1, 4);
                else if (accepted >= 4) streak = std::max(1, streak);
                else streak = 0;
            } else {
                streak = 0;
                if (was_stream_cont && prev_cursor >= 0) {
                    // Active copy stream hit an edit hunk: anchor matched at prev_cursor + 1; hold cursor for re-anchor.
                    cursor = prev_cursor + 1;
                    cursor_from_sess = prev_from_sess;
                    stale_steps = 1;
                } else if (prev_cursor >= 0) {
                    // Speculative re-anchor missed: restore prior cursor without corrupting edit-hunk anchor.
                    cursor = prev_cursor;
                    cursor_from_sess = prev_from_sess;
                    stale_steps = prev_stale + 1;
                    if (stale_steps > kMaxStaleSteps) {
                        cursor = -1;
                        stale_steps = 0;
                    }
                } else {
                    cursor = -1;
                    stale_steps = 0;
                }
            }
        } else {
            streak = 0;
            if (cursor >= 0 && ++stale_steps > kMaxStaleSteps) {
                cursor = -1;
                stale_steps = 0;
            }
        }
    }
};

// Lossless Hybrid DFlash 2 + ContextCopy V2 tail planner (pure C++20, unit-testable).
// After DFlash 2 selects k_df (<= 7) draft tokens, checks if appending k_tail ContextCopy tokens
// (1 + k_df + k_tail <= 16) increases expected tok/ms over verifying the DFlash prefix alone.
struct HybridTailPolicy {
    static constexpr int   kMaxTotalK          = 31;    // M <= 32 fused verify
    static constexpr float kMinSurvivalGreedy  = 0.25f;
    static constexpr float kMinSurvivalSampled = 0.35f;
    static constexpr float kMinGainRatio       = 1.02f; // require >= 2% net expected tok/ms gain

    static int choose_tail_k(int k_df, float s_df_all, float exp_df_tok, int avail_tail, int max_total_k,
                             bool is_greedy, bool cur_near, int match_len, const DynHorizon& dyn) noexcept {
        const float min_surv = is_greedy ? kMinSurvivalGreedy : kMinSurvivalSampled;
        const int cap_total = std::min(max_total_k, kMaxTotalK);
        if (k_df < 1 || avail_tail < 1 || cap_total <= k_df || s_df_all < min_surv) return 0;
        const int max_tail = std::min(avail_tail, cap_total - k_df);
        const float base_rate = exp_df_tok / (dyn.rho_draft + dyn.scale_m32(1 + k_df));
        const float p_tail = is_greedy
            ? ((cur_near || match_len >= 6) ? 0.96f : 0.90f)
            : (cur_near ? 0.92f : 0.85f);
        float S_tail = s_df_all;
        float exp_tok = exp_df_tok;
        int best_tail = 0;
        float best_rate = base_rate * kMinGainRatio;
        for (int kt = 1; kt <= max_tail; ++kt) {
            S_tail *= p_tail;
            exp_tok += S_tail;
            const float rate = exp_tok / (dyn.rho_draft + dyn.scale_m32(1 + k_df + kt));
            if (rate > best_rate) {
                best_rate = rate;
                best_tail = kt;
            }
        }
        return best_tail;
    }
};

// ============================================================================
// Dynamic Entropy-Guided Verification Tree Builder & Lossless Multi-Branch Verifier
// ============================================================================
struct SpecTreePlan {
    static constexpr int kMaxNodes = 32;
    int      n_nodes = 0;
    int      tokens[kMaxNodes] = {};
    int32_t  parent[kMaxNodes] = {};
    int      depth[kMaxNodes] = {};
    float    survival[kMaxNodes] = {};
    // For sampled verification: node_has_dist[v] is true iff child v was stochastically drawn from node_dist[v];
    // false for deterministic alt / ContextCopy children (whose proposal distribution is Dirac delta(tokens[v])).
    bool     node_has_dist[kMaxNodes] = {};
    DraftDist node_dist[kMaxNodes] = {};
    uint8_t  node_kind[kMaxNodes] = {}; // 0=root, 1=spine_b1, 2=spine_b2, 3=copy, 4=off_spine
    bool     is_tree = false;          // true when any node has parent[i] != i - 1
    int      n_spine_b1 = 0;           // post-prune count of Block 1 spine nodes
    int      n_spine_b2 = 0;           // post-prune count of Block 2 chained spine nodes
    int      n_copy_nodes = 0;         // post-prune count of hybrid ContextCopy branch nodes
    float    expected_tokens = 1.0f;   // 1 + sum_{i=1..n_nodes-1} survival[i]
    float    expected_rate = 0.0f;     // expected_tokens / effective cost (including real tree overhead)
};

struct TreeVerifyOutcome {
    int  accepted = 0;                 // number of accepted draft tokens (depth of final accepted node)
    int  keep = 1;                     // path_len == 1 + accepted (includes root 0; accepted EOS is uncommitted)
    bool hit_eos = false;
    bool path_is_linear = true;        // true iff path[t] == t for all t < keep
    uint32_t path[SpecTreePlan::kMaxNodes] = {}; // accepted tree node indices in ascending depth order
};

// Priority-queue entropy-guided verification tree builder (pure C++20, unit-testable).
// Expands the highest-expected-value nodes in topological order and (when dyn_prune == true)
// prunes to the Bayes-optimal prefix M* maximizing (1 + sum S(u)) / (rho_draft + scale_m32(M)).
template <typename OffSpineScoreFn>
inline SpecTreePlan build_entropy_tree(
    int anchor_token,
    const DraftDist* b1_dists, int b1_len,
    const DraftDist* b2_dists, int b2_len,
    const int* copy_cont, int copy_len, float copy_p,
    int max_nodes,
    bool is_greedy,
    const DynHorizon& dyn,
    bool dyn_prune,
    float extra_draft_rho,
    OffSpineScoreFn&& score_off_spine_child,
    int decode_cap = 32)
{
    SpecTreePlan plan{};
    const int budget = std::clamp(max_nodes, 2, SpecTreePlan::kMaxNodes);
    plan.n_nodes = 1;
    plan.tokens[0] = anchor_token;
    plan.parent[0] = -1;
    plan.depth[0] = 0;
    plan.survival[0] = 1.0f;

    struct Cand {
        int       parent_idx;
        int       tok;
        int       depth;        // child depth (1-based)
        float     surv;         // cumulative root->child survival probability
        float     score;        // priority key
        bool      is_spine;     // Block 1/2 primary spine
        bool      is_b2;
        bool      is_copy;
        int       copy_offset;  // next index in copy_cont if is_copy
        bool      has_dist;     // true iff stochastically sampled from dist
        DraftDist dist;
    };

    std::vector<Cand> pq;
    pq.reserve(96);

    // Track attached children tokens per parent to guarantee strictly distinct siblings.
    int child_toks[SpecTreePlan::kMaxNodes][8];
    int child_cnt[SpecTreePlan::kMaxNodes] = {};
    auto has_child_tok = [&](int p, int tok) -> bool {
        for (int i = 0; i < child_cnt[p]; ++i)
            if (child_toks[p][i] == tok) return true;
        return false;
    };

    auto push_dist_children = [&](int parent_idx, int child_depth, float parent_surv,
                                  const DraftDist& dd, bool is_primary_spine, bool is_b2) {
        if (dd.count == 0u || parent_idx < 0 || parent_idx >= SpecTreePlan::kMaxNodes) return;
        const int max_branch = (child_depth <= 3) ? 3 : ((child_depth <= 6) ? 2 : 1);
        const int n_cand = std::min<int>(static_cast<int>(dd.count), 8);

        // Primary child: sampled_id in sampled mode (with full DraftDist), top-1 in greedy mode.
        // Match DynHorizon::observe confidence formula identically (q_top1 greedy, 0.5*(q_top1+sampled_q) sampled).
        const int primary_tok = static_cast<int>(dd.sampled_id);
        const float primary_conf = std::clamp(
            is_greedy ? dd.q_top1 : (0.5f * dd.q_top1 + 0.5f * dd.sampled_q), 0.0f, 1.0f);
        const float p0 = dyn.prob_of_conf(primary_conf);
        if (!has_child_tok(parent_idx, primary_tok)) {
            Cand c{};
            c.parent_idx = parent_idx;
            c.tok = primary_tok;
            c.depth = child_depth;
            c.surv = parent_surv * p0;
            c.score = c.surv;
            c.is_spine = is_primary_spine;
            c.is_b2 = is_b2;
            c.has_dist = (!is_greedy && is_primary_spine);
            if (c.has_dist) c.dist = dd;
            pq.push_back(c);
        }

        // Off-spine alternative branches at genuinely high-entropy splits (calibrated via dyn.prob_of_conf).
        if (max_branch >= 2 && child_depth <= 3 && n_cand >= 2 && parent_surv >= 0.25f && primary_conf < 0.72f) {
            int added = 0;
            float rem_surv = parent_surv * std::max(0.0f, 1.0f - p0);
            for (int k = 0; k < n_cand && added < max_branch - 1; ++k) {
                const int alt_tok = static_cast<int>(dd.cands[k].id);
                if (alt_tok == primary_tok || has_child_tok(parent_idx, alt_tok)) continue;
                const float raw_q = std::clamp(dd.cands[k].val, 0.0f, 1.0f);
                const float min_q = (added == 0) ? 0.18f : 0.25f;
                if (raw_q < min_q) continue;
                if (added == 1 && primary_conf >= 0.52f) continue;
                const float cal_alt = dyn.prob_of_conf(raw_q) * (is_greedy ? 0.78f : 0.85f);
                const float alt_surv = std::min(rem_surv * 0.85f, parent_surv * cal_alt);
                if (alt_surv < 0.08f) continue;
                Cand c{};
                c.parent_idx = parent_idx;
                c.tok = alt_tok;
                c.depth = child_depth;
                c.surv = alt_surv;
                c.score = alt_surv;
                c.is_spine = false;
                c.is_b2 = is_b2;
                c.has_dist = false; // deterministic alt -> Dirac delta proposal (100% lossless!)
                pq.push_back(c);
                rem_surv = std::max(0.0f, rem_surv - alt_surv);
                ++added;
            }
        }
    };

    // Seed root's children from Block 1 position 0.
    if (b1_dists != nullptr && b1_len > 0) {
        push_dist_children(0, 1, 1.0f, b1_dists[0], /*is_primary_spine=*/true, /*is_b2=*/false);
    }
    // Optional hybrid ContextCopy branch at root (when distinct from Block 1 top-1).
    if (copy_cont != nullptr && copy_len > 0) {
        Cand cc{};
        cc.parent_idx = 0;
        cc.tok = copy_cont[0];
        cc.depth = 1;
        cc.surv = std::clamp(copy_p, 0.10f, 0.96f);
        cc.score = cc.surv;
        cc.is_copy = true;
        cc.copy_offset = 1;
        cc.has_dist = false;
        pq.push_back(cc);
    }

    // Track which node index sits at the tip of the Block 1 primary spine (depth 1..b1_len).
    bool on_b1_spine[SpecTreePlan::kMaxNodes] = {};
    on_b1_spine[0] = true;

    // Track per-prefix expected accepted tokens & whether prefix has any fork for Bayes-optimal dynamic pruning.
    float exp_tok_prefix[SpecTreePlan::kMaxNodes + 1] = {};
    bool  has_fork_prefix[SpecTreePlan::kMaxNodes + 1] = {};
    exp_tok_prefix[1] = 1.0f;
    has_fork_prefix[1] = false;

    while (plan.n_nodes < budget && !pq.empty()) {
        // Pick highest-score candidate (ties broken by shallower depth, then primary spine).
        size_t best_i = 0;
        for (size_t i = 1; i < pq.size(); ++i) {
            const Cand& a = pq[i];
            const Cand& b = pq[best_i];
            if (a.score > b.score + 1e-6f ||
                (std::fabs(a.score - b.score) <= 1e-6f && (a.depth < b.depth || (a.depth == b.depth && a.is_spine && !b.is_spine)))) {
                best_i = i;
            }
        }
        Cand chosen = pq[best_i];
        pq.erase(pq.begin() + static_cast<std::ptrdiff_t>(best_i));

        if (chosen.parent_idx < 0 || chosen.parent_idx >= plan.n_nodes) continue;
        if (child_cnt[chosen.parent_idx] >= 8 || has_child_tok(chosen.parent_idx, chosen.tok)) continue;
        if (chosen.depth >= SpecTreePlan::kMaxNodes) continue;

        const int nid = plan.n_nodes++;
        plan.tokens[nid] = chosen.tok;
        plan.parent[nid] = chosen.parent_idx;
        plan.depth[nid] = chosen.depth;
        plan.survival[nid] = chosen.surv;
        plan.node_has_dist[nid] = chosen.has_dist;
        if (chosen.has_dist) plan.node_dist[nid] = chosen.dist;
        child_toks[chosen.parent_idx][child_cnt[chosen.parent_idx]++] = chosen.tok;
        exp_tok_prefix[plan.n_nodes] = exp_tok_prefix[plan.n_nodes - 1] + chosen.surv;
        has_fork_prefix[plan.n_nodes] = has_fork_prefix[plan.n_nodes - 1] || (chosen.parent_idx != nid - 1);

        if (chosen.is_copy) {
            plan.node_kind[nid] = 3u;
            if (chosen.copy_offset < copy_len && chosen.depth + 1 < SpecTreePlan::kMaxNodes) {
                Cand nc{};
                nc.parent_idx = nid;
                nc.tok = copy_cont[chosen.copy_offset];
                nc.depth = chosen.depth + 1;
                nc.surv = chosen.surv * std::clamp(copy_p, 0.10f, 0.96f);
                nc.score = nc.surv;
                nc.is_copy = true;
                nc.copy_offset = chosen.copy_offset + 1;
                nc.has_dist = false;
                pq.push_back(nc);
            }
            continue;
        }

        if (chosen.is_spine && !chosen.is_b2 && on_b1_spine[chosen.parent_idx]) {
            on_b1_spine[nid] = true;
            plan.node_kind[nid] = 1u;
            const int next_d = chosen.depth + 1;
            if (next_d <= b1_len && b1_dists != nullptr) {
                push_dist_children(nid, next_d, chosen.surv, b1_dists[next_d - 1], /*is_primary_spine=*/true, /*is_b2=*/false);
            } else if (next_d == b1_len + 1 && b2_dists != nullptr && b2_len > 0) {
                // Chain Block 2 onto the tip of Block 1 spine!
                push_dist_children(nid, next_d, chosen.surv, b2_dists[0], /*is_primary_spine=*/true, /*is_b2=*/true);
            }
        } else if (chosen.is_spine && chosen.is_b2) {
            plan.node_kind[nid] = 2u;
            const int b2_idx = chosen.depth - b1_len; // next Block 2 position (0-based)
            if (b2_idx >= 0 && b2_idx < b2_len && b2_dists != nullptr) {
                push_dist_children(nid, chosen.depth + 1, chosen.surv, b2_dists[b2_idx], /*is_primary_spine=*/true, /*is_b2=*/true);
            }
        } else if (!chosen.is_b2 && chosen.depth < b1_len && chosen.surv >= 0.08f) {
            plan.node_kind[nid] = 4u;
            // Off-spine branch inside Block 1: score its exact pairwise child distribution!
            DraftDist child_dd{};
            if (score_off_spine_child(chosen.depth, chosen.tok, child_dd) && child_dd.count > 0u) {
                push_dist_children(nid, chosen.depth + 1, chosen.surv, child_dd, /*is_primary_spine=*/false, /*is_b2=*/false);
            }
        } else {
            plan.node_kind[nid] = 4u;
        }
    }

    // Honest measured tree overhead (Tree-WY GDN + tree QSA + deferred attn_commit + sampled BTV opportunity cost).
    auto tree_overhead_for = [&](int m, bool forked) -> float {
        if (!forked) return 0.0f;
        const float gpu_oh = (m <= 8) ? 0.105f : ((m <= 16) ? 0.085f : 0.060f);
        const float btv_oh = is_greedy ? 0.0f : 0.050f;
        return gpu_oh + btv_oh;
    };

    // Bayes-optimal dynamic pruning: keep the prefix M* in [2..n_nodes] maximizing expected tok/ms!
    const float rho = dyn.rho_draft + extra_draft_rho;
    if (dyn_prune && plan.n_nodes > 2) {
        int best_m = 2;
        float best_rate = -1.0f;
        for (int m = 2; m <= plan.n_nodes; ++m) {
            const float oh = tree_overhead_for(m, has_fork_prefix[m]);
            const float rate = exp_tok_prefix[m] / (rho + oh + dyn.scale_m32_cap(m, decode_cap));
            if (rate > best_rate) {
                best_rate = rate;
                best_m = m;
            }
        }
        plan.n_nodes = best_m;
    }

    // Recompute exact post-prune counters (so DynHorizon::observe never sees pruned spine nodes!).
    plan.n_spine_b1 = 0;
    plan.n_spine_b2 = 0;
    plan.n_copy_nodes = 0;
    plan.is_tree = false;
    for (int i = 1; i < plan.n_nodes; ++i) {
        if (plan.parent[i] != i - 1) plan.is_tree = true;
        if (plan.node_kind[i] == 1u) ++plan.n_spine_b1;
        else if (plan.node_kind[i] == 2u) ++plan.n_spine_b2;
        else if (plan.node_kind[i] == 3u) ++plan.n_copy_nodes;
    }
    plan.expected_tokens = exp_tok_prefix[plan.n_nodes];
    plan.expected_rate = plan.expected_tokens /
        (rho + tree_overhead_for(plan.n_nodes, plan.is_tree) + dyn.scale_m32_cap(plan.n_nodes, decode_cap));
    return plan;
}

// 100% Lossless multi-branch tree verification (both T=0 greedy AND T>0 sampled with exact presence_penalty).
// Observes ONLY accepted non-EOS child tokens into `sampler` (never rejected siblings or bonus/correction token).
template <typename LazyLogitsFn>
inline TreeVerifyOutcome verify_tree_lossless(
    const SpecTreePlan& plan,
    const uint32_t* argmax_ids,
    Sampler* sampler,
    const LogitCand* all_cands,
    const uint32_t* cand_cnts,
    uint32_t max_cands,
    int vocab_size,
    LazyLogitsFn&& lazy_row_logits,
    const std::vector<int>& eos_ids,
    std::vector<int>& out_tokens)
{
    TreeVerifyOutcome out{};
    out.accepted = 0;
    out.keep = 1;
    out.hit_eos = false;
    out.path[0] = 0u;
    out.path_is_linear = true;
    if (plan.n_nodes <= 0) return out;

    // Build per-node child lists in ascending node order (spine/highest-priority child first).
    int children[SpecTreePlan::kMaxNodes][SpecTreePlan::kMaxNodes];
    int n_children[SpecTreePlan::kMaxNodes] = {};
    for (int v = 1; v < plan.n_nodes; ++v) {
        const int p = plan.parent[v];
        if (p >= 0 && p < plan.n_nodes) children[p][n_children[p]++] = v;
    }

    const bool greedy = (sampler == nullptr || sampler->is_greedy());
    int u = 0;
    while (true) {
        const int nc = n_children[u];
        if (greedy) {
            const int tok = static_cast<int>(argmax_ids[u]);
            out_tokens.push_back(tok);
            int matched_v = -1;
            for (int c = 0; c < nc; ++c) {
                const int v = children[u][c];
                if (plan.tokens[v] == tok) {
                    matched_v = v;
                    break;
                }
            }
            if (matched_v < 0) {
                if (is_eos_id(tok, eos_ids)) out.hit_eos = true;
                break;
            }
            if (is_eos_id(tok, eos_ids)) {
                out.hit_eos = true;
                break; // accepted EOS ends round uncommitted
            }
            ++out.accepted;
            out.path[out.keep] = static_cast<uint32_t>(matched_v);
            if (out.path[out.keep] != static_cast<uint32_t>(out.keep)) out.path_is_linear = false;
            ++out.keep;
            u = matched_v;
        } else {
            const LogitCand* gc = all_cands ? (all_cands + static_cast<size_t>(u) * max_cands) : nullptr;
            const uint32_t cnt = cand_cnts ? cand_cnts[u] : 0u;
            if (nc == 0) {
                const int bonus = gc
                    ? sampler->sample_from_cands(gc, cnt, max_cands, lazy_row_logits(u), vocab_size)
                    : sampler->sample(lazy_row_logits(u), vocab_size);
                out_tokens.push_back(bonus);
                if (is_eos_id(bonus, eos_ids)) out.hit_eos = true;
                break;
            }
            int c_toks[SpecTreePlan::kMaxNodes];
            const DraftDist* c_dists[SpecTreePlan::kMaxNodes];
            for (int c = 0; c < nc; ++c) {
                const int v = children[u][c];
                c_toks[c] = plan.tokens[v];
                c_dists[c] = plan.node_has_dist[v] ? &plan.node_dist[v] : nullptr;
            }
            int chosen_c = -1;
            const int tok = sampler->verify_tree_node_sequential(
                gc, cnt, all_cands ? max_cands : 0u, lazy_row_logits(u), vocab_size,
                c_toks, c_dists, nc, chosen_c);
            out_tokens.push_back(tok);
            if (chosen_c < 0) {
                if (is_eos_id(tok, eos_ids)) out.hit_eos = true;
                break;
            }
            const int matched_v = children[u][chosen_c];
            if (is_eos_id(tok, eos_ids)) {
                out.hit_eos = true;
                break; // accepted EOS ends round uncommitted
            }
            sampler->observe(tok); // exact presence_penalty updated ONLY along accepted ancestor path!
            ++out.accepted;
            out.path[out.keep] = static_cast<uint32_t>(matched_v);
            if (out.path[out.keep] != static_cast<uint32_t>(out.keep)) out.path_is_linear = false;
            ++out.keep;
            u = matched_v;
        }
    }
    return out;
}

} // namespace mi::spec
