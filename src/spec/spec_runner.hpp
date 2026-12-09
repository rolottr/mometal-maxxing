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
    static constexpr int     kMaxPldK       = 15; // fused M <= 16 decode verify

    // Bayes-optimal PLD verify length k in [1, min(avail, kMaxPldK)] against measured M=1..16 cost curve.
    // Automatically takes k up to 15 (M=16) on confirmed/long copy runs where M/T_verify(M) peaks at M=16,
    // while capping at k <= 7 (M=8) if avail is only 8..9 (avoiding the M=9..10 step cost) or on unconfirmed
    // sampled re-anchors.
    static int choose_pld_cap(int avail, bool is_greedy, bool was_stream_cont, int streak,
                              bool cur_near, int match_len, const DynHorizon& dyn) noexcept {
        const int lim = std::min(avail, kMaxPldK);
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
            const float rate = exp_tok / dyn.scale_m16(k + 1);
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
    static constexpr int   kMaxTotalK          = 15;    // M <= 16 fused verify
    static constexpr float kMinSurvivalGreedy  = 0.25f;
    static constexpr float kMinSurvivalSampled = 0.35f;
    static constexpr float kMinGainRatio       = 1.02f; // require >= 2% net expected tok/ms gain

    static int choose_tail_k(int k_df, float s_df_all, float exp_df_tok, int avail_tail, int max_total_k,
                             bool is_greedy, bool cur_near, int match_len, const DynHorizon& dyn) noexcept {
        const float min_surv = is_greedy ? kMinSurvivalGreedy : kMinSurvivalSampled;
        const int cap_total = std::min(max_total_k, kMaxTotalK);
        if (k_df < 1 || avail_tail < 1 || cap_total <= k_df || s_df_all < min_surv) return 0;
        const int max_tail = std::min(avail_tail, cap_total - k_df);
        const float base_rate = exp_df_tok / (dyn.rho_draft + dyn.scale_m16(1 + k_df));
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
            const float rate = exp_tok / (dyn.rho_draft + dyn.scale_m16(1 + k_df + kt));
            if (rate > best_rate) {
                best_rate = rate;
                best_tail = kt;
            }
        }
        return best_tail;
    }
};

} // namespace mi::spec
