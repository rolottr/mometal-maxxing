#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace mi {

struct SuffixBranch {
    static constexpr int MAX_CONT = 128;
    int cont[MAX_CONT]; // Only [0..cont_len-1] is initialized.
    int cont_len = 0;
    int match_len = 0;
    int count = 0;
    bool from_session = false;
    int32_t best_pos = -1; // Arena index of matched anchor
};

struct SuffixResult {
    SuffixBranch b[2];
    int n_branches = 0;
};

// Continuation candidate returned by SuffixCache::lookup_hpyp_dist.
struct HpypSuffixCand {
    static constexpr int MAX_CONT = 32;
    int tok = -1;
    float prob = 0.0f;          // Pitman-Yor discounted predictive probability (sums to 1 over cands)
    int count = 0;              // Occurrence count across probed matches
    int match_len = 0;          // Longest suffix match length for this continuation
    int32_t best_pos = -1;      // Arena index of the best match, for cursor tracking
    bool from_session = false;
    int cont[MAX_CONT];         // Multi-token continuation starting at tok (`cont[0] == tok`)
    int cont_len = 0;
};

struct HpypSuffixDist {
    static constexpr int MAX_CANDS = 8;
    HpypSuffixCand cands[MAX_CANDS];
    int n_cands = 0;
    int best_match_len = 0;
    int total_count = 0;
    bool cursor_locked = false;
    bool from_session = false;
    int32_t best_pos = -1;
};

// Suffix index: matches suffixes of length 3..32 and returns up to two continuation branches of up to 128 tokens.
// Keeps 3-gram and 6-gram hash tables, 8 positions per bucket, for two arenas:
//   1. Session arena (prompt, generation and earlier turns; compacted when it reaches MAX_SESSION_TOKENS)
//   2. Repo arena (indexed once via --suffix-dir, kept across turns, tables allocated on first use)
// A -1 sentinel separates turns and files so n-grams do not cross document boundaries.
class SuffixCache {
public:
    static constexpr uint32_t SESS_MASK = 262143u;
    static constexpr uint32_t REPO_MASK = 262143u;
    static constexpr size_t MAX_SESSION_TOKENS = 524288u;
    static constexpr size_t KEEP_SESSION_TOKENS = 262144u;
    static constexpr size_t MAX_REPO_TOKENS = 2000000u;

    struct Slot8 {
        int32_t p[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
        inline void push(int32_t idx) {
            p[7] = p[6]; p[6] = p[5]; p[5] = p[4]; p[4] = p[3];
            p[3] = p[2]; p[2] = p[1]; p[1] = p[0]; p[0] = idx;
        }
    };

    SuffixCache() : sess_tbl3_(SESS_MASK + 1u), sess_tbl6_(SESS_MASK + 1u) {
        sess_tokens_.reserve(16384);
    }

    size_t session_token_count() const { return sess_tokens_.size(); }
    uint64_t compact_epoch() const { return compact_epoch_; }
    size_t last_compact_drop() const { return last_compact_drop_; }

    static inline uint32_t hash3(int a, int b, int c) {
        uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9E3779B97F4A7C15ull;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xBF58476D1CE4E5B9ull;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0x94D049BB133111EBull;
        h ^= (h >> 33);
        return static_cast<uint32_t>(h);
    }

    static inline uint32_t hash6(int a, int b, int c, int d, int e, int f) {
        uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9E3779B97F4A7C15ull;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xBF58476D1CE4E5B9ull;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0x94D049BB133111EBull;
        h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ull;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(d)) * 0x9E3779B97F4A7C15ull;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(e)) * 0x94D049BB133111EBull;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(f)) * 0xD6E8FEB86659FD93ull;
        h ^= (h >> 33);
        return static_cast<uint32_t>(h);
    }

    // Insert a turn separator so n-grams do not span turns. Earlier turns stay indexed.
    void begin_turn() {
        if (!sess_tokens_.empty() && sess_tokens_.back() != -1) {
            sess_tokens_.push_back(-1);
        }
        if (sess_tokens_.size() >= MAX_SESSION_TOKENS) {
            compact_session();
        }
    }

    // Exchanges the session arena (tokens, tables, dedup signatures, compaction epoch) with other's; the repo arenas stay.
    // A model with several sequences parks the session of each sequence that is not selected in its own SuffixCache.
    void swap_session(SuffixCache& other) noexcept {
        std::swap(indexed_prefixes_, other.indexed_prefixes_);
        std::swap(indexed_prefix_count_, other.indexed_prefix_count_);
        std::swap(indexed_prefix_cursor_, other.indexed_prefix_cursor_);
        std::swap(indexed_blocks_, other.indexed_blocks_);
        std::swap(indexed_block_count_, other.indexed_block_count_);
        std::swap(indexed_block_cursor_, other.indexed_block_cursor_);
        std::swap(compact_epoch_, other.compact_epoch_);
        std::swap(last_compact_drop_, other.last_compact_drop_);
        sess_tokens_.swap(other.sess_tokens_);
        sess_tbl3_.swap(other.sess_tbl3_);
        sess_tbl6_.swap(other.sess_tbl6_);
    }

    // Clear the session arena while keeping the repo arena (--suffix-dir) intact.
    void clear_session() {
        if (sess_tokens_.empty()) return;
        sess_tokens_.clear();
        std::memset(sess_tbl3_.data(), 0xFF, sess_tbl3_.size() * sizeof(Slot8));
        std::memset(sess_tbl6_.data(), 0xFF, sess_tbl6_.size() * sizeof(Slot8));
        ++compact_epoch_;
        last_compact_drop_ = 0;
        indexed_prefix_count_ = 0;
        indexed_prefix_cursor_ = 0;
        indexed_block_count_ = 0;
        indexed_block_cursor_ = 0;
    }

    void push_session_token(int tok) {
        if (tok < 0) { begin_turn(); return; }
        if (sess_tokens_.size() >= MAX_SESSION_TOKENS) {
            compact_session();
        }
        int32_t idx = static_cast<int32_t>(sess_tokens_.size());
        sess_tokens_.push_back(tok);
        if (idx >= 2) {
            int t0 = sess_tokens_[idx - 2];
            int t1 = sess_tokens_[idx - 1];
            if (t0 >= 0 && t1 >= 0) {
                sess_tbl3_[hash3(t0, t1, tok) & SESS_MASK].push(idx);
                if (idx >= 5) {
                    int p0 = sess_tokens_[idx - 5];
                    int p1 = sess_tokens_[idx - 4];
                    int p2 = sess_tokens_[idx - 3];
                    if (p0 >= 0 && p1 >= 0 && p2 >= 0) {
                        sess_tbl6_[hash6(p0, p1, p2, t0, t1, tok) & SESS_MASK].push(idx);
                    }
                }
            }
        }
    }

    void push_session_tokens(const int* toks, size_t n) {
        if (!toks || n == 0) return;
        const size_t want = std::min(sess_tokens_.size() + n, MAX_SESSION_TOKENS);
        if (want > sess_tokens_.capacity()) sess_tokens_.reserve(want);
        const uint64_t ep_before = compact_epoch_;
        for (size_t i = 0; i < n; ++i) {
            push_session_token(toks[i]);
        }
        // Record complete 4096-token blocks so a later ingest_restored_prefix skips them.
        if (n >= DEDUP_BLOCK && (compact_epoch_ == ep_before || n <= KEEP_SESSION_TOKENS)) {
            const size_t n_blocks = n / DEDUP_BLOCK;
            for (size_t b = 0; b < n_blocks; ++b) {
                record_indexed_block(hash_block(toks + b * DEDUP_BLOCK, DEDUP_BLOCK));
            }
        }
    }

    // Ingest a prefix restored from a RAM or disk snapshot. Whole-prefix signatures and 4096-token block
    // hashes skip what is already indexed, so a growing prefix (`P_1 < P_2 < P_3`) is indexed only from
    // its first unindexed block. Returns true if tokens were pushed.
    bool ingest_restored_prefix(const int* toks, size_t n) {
        if (!toks || n == 0) return false;
        const uint64_t h = hash_span(toks, n);
        for (size_t k = 0; k < indexed_prefix_count_; ++k) {
            if (indexed_prefixes_[k].len == n && indexed_prefixes_[k].hash == h) {
                return false;
            }
        }

        // Skip leading 4096-token blocks already indexed since the last compaction.
        const size_t n_blocks = n / DEDUP_BLOCK;
        size_t first_missing = 0;
        while (first_missing < n_blocks) {
            const uint64_t bh = hash_block(toks + first_missing * DEDUP_BLOCK, DEDUP_BLOCK);
            if (!has_indexed_block(bh)) break;
            ++first_missing;
        }
        const size_t start = first_missing * DEDUP_BLOCK;
        if (start >= n) {
            record_indexed_prefix(n, h);
            return false;
        }

        // Start 6 tokens early so the 3-grams and 6-grams that end in the first new tokens are indexed.
        const size_t push_from = (start >= 6u) ? (start - 6u) : 0u;
        const size_t push_len = n - push_from;
        begin_turn();
        const uint64_t ep_before = compact_epoch_;
        const size_t want = std::min(sess_tokens_.size() + push_len, MAX_SESSION_TOKENS);
        if (want > sess_tokens_.capacity()) sess_tokens_.reserve(want);
        for (size_t i = push_from; i < n; ++i) {
            push_session_token(toks[i]);
        }
        if (compact_epoch_ == ep_before) {
            for (size_t b = first_missing; b < n_blocks; ++b) {
                record_indexed_block(hash_block(toks + b * DEDUP_BLOCK, DEDUP_BLOCK));
            }
            record_indexed_prefix(n, h);
        }
        return true;
    }

    void add_repo_doc(const int* tokens, int n_tokens) {
        if (!tokens || n_tokens < 4) return;
        if (repo_tokens_.size() >= MAX_REPO_TOKENS) return;
        if (repo_tbl3_.empty()) {
            repo_tbl3_.resize(REPO_MASK + 1u);
            repo_tbl6_.resize(REPO_MASK + 1u);
        }
        if (!repo_tokens_.empty() && repo_tokens_.back() != -1) {
            repo_tokens_.push_back(-1);
        }
        size_t budget = MAX_REPO_TOKENS - repo_tokens_.size();
        int take = static_cast<int>(std::min<size_t>(static_cast<size_t>(n_tokens), budget));
        for (int i = 0; i < take; ++i) {
            int tok = tokens[i];
            int32_t idx = static_cast<int32_t>(repo_tokens_.size());
            repo_tokens_.push_back(tok);
            if (tok >= 0 && idx >= 2) {
                int t0 = repo_tokens_[idx - 2];
                int t1 = repo_tokens_[idx - 1];
                if (t0 >= 0 && t1 >= 0) {
                    repo_tbl3_[hash3(t0, t1, tok) & REPO_MASK].push(idx);
                    if (idx >= 5) {
                        int p0 = repo_tokens_[idx - 5];
                        int p1 = repo_tokens_[idx - 4];
                        int p2 = repo_tokens_[idx - 3];
                        if (p0 >= 0 && p1 >= 0 && p2 >= 0) {
                            repo_tbl6_[hash6(p0, p1, p2, t0, t1, tok) & REPO_MASK].push(idx);
                        }
                    }
                }
            }
        }
    }

    size_t repo_token_count() const { return repo_tokens_.size(); }

    // Look up the longest matching suffixes ending with (..., hist[H-2], hist[H-1], anchor_tok).
    // Returns up to 2 branches with distinct first tokens, best score first (up to SuffixBranch::MAX_CONT tokens each).
    // `cursor_hint` (arena position of the last accepted token before anchor_tok) adds a direct probe of
    // [cursor_hint-8 .. cursor_hint+96], which finds positions Slot8 has evicted, and a rank bonus near the cursor.
    SuffixResult lookup(
        const std::vector<int>& hist,
        int anchor_tok,
        int prefer_first = -1,
        int max_draft = 7,
        int32_t cursor_hint = -1,
        bool cursor_from_sess = true
    ) const {
        SuffixResult res; // cont[] is left uninitialized; the scalar fields have default initializers.
        const int H = static_cast<int>(hist.size());
        if (H < 2 || anchor_tok < 0 || max_draft <= 0) return res;
        const int s1 = hist[H - 1];
        const int s2 = hist[H - 2];
        if (s1 < 0 || s2 < 0) return res;
        const int lim_draft = std::min(max_draft, SuffixBranch::MAX_CONT);

        // Sequential cursor fast path: if exp_p = cursor_hint + 1 matches with mlen >= 16 and has at
        // least min(lim_draft, 16) non-sentinel continuation tokens, return it without probing the
        // four 8 MiB hash tables.
        if (cursor_hint >= 1) {
            const std::vector<int32_t>& f_arena = cursor_from_sess ? sess_tokens_ : repo_tokens_;
            const int32_t fN = static_cast<int32_t>(f_arena.size());
            const int32_t exp_p = cursor_hint + 1;
            if (exp_p >= 2 && exp_p + 1 < fN) {
                const int32_t* fa = f_arena.data();
                const bool in_periodic_tail =
                    cursor_from_sess && exp_p >= fN - 16 && (fN - 1 - exp_p) < lim_draft;
                if (!in_periodic_tail && fa[cursor_hint] >= 0 &&
                    fa[exp_p] == anchor_tok && fa[exp_p - 1] == s1 && fa[exp_p - 2] == s2) {
                    const int next0 = fa[exp_p + 1];
                    if (next0 >= 0 && (prefer_first < 0 || next0 == prefer_first)) {
                        int mlen = 3;
                        const int max_back = std::min({32, static_cast<int>(exp_p) + 1, H + 1});
                        while (mlen < max_back) {
                            const int tok_a = fa[exp_p - mlen];
                            const int tok_h = hist[H - mlen];
                            if (tok_a < 0 || tok_a != tok_h) break;
                            ++mlen;
                        }
                        if (mlen >= 16) {
                            int clen = 0;
                            while (clen < lim_draft && (exp_p + 1 + clen) < fN) {
                                const int nt = fa[exp_p + 1 + clen];
                                if (nt < 0) break;
                                res.b[0].cont[clen++] = nt;
                            }
                            if (clen >= std::min(lim_draft, 16)) {
                                res.b[0].cont_len = clen;
                                res.b[0].match_len = mlen;
                                res.b[0].count = 1;
                                res.b[0].from_session = cursor_from_sess;
                                res.b[0].best_pos = exp_p;
                                res.n_branches = 1;
                                return res;
                            }
                        }
                    }
                }
            }
        }

        const uint32_t h3 = hash3(s2, s1, anchor_tok);
        const bool has_h6 = (H >= 5 && hist[H - 3] >= 0 && hist[H - 4] >= 0 && hist[H - 5] >= 0);
        const uint32_t h6 = has_h6
            ? hash6(hist[H - 5], hist[H - 4], hist[H - 3], s2, s1, anchor_tok)
            : 0u;
        const int probe_clen_lim = std::min(lim_draft, 16);

        struct Cand {
            int next0 = -1;
            int32_t best_pos = -1;
            int cont_len = 0;
            int best_len = 0;
            int best_rank = -1000000;
            int best_cursor_bonus = 0;
            int best_recency_bonus = 0;
            int count = 0;
            bool from_session = false;
            bool best_from_session = false;
            bool best_periodic = false;
            int best_period = 0;
            int score = -1;
        };
        static constexpr int MAX_CANDS = 32;
        Cand cands[MAX_CANDS];
        int nc = 0;

        auto eval_pos = [&](const std::vector<int32_t>& arena, int32_t p, bool is_sess,
                            int32_t cur_doc_beg, int32_t cur_doc_end) {
            const int N = static_cast<int>(arena.size());
            const int32_t* a = arena.data();
            if (p < 2 || p >= N || (!is_sess && p + 1 >= N)) return;
            if (a[p] != anchor_tok || a[p - 1] != s1 || a[p - 2] != s2) return;

            // Longest suffix match length, 3..32.
            int mlen = 3;
            int max_back = std::min({32, static_cast<int>(p) + 1, H + 1});
            while (mlen < max_back) {
                int tok_a = a[p - mlen];
                int tok_h = hist[H - mlen];
                if (tok_a < 0 || tok_a != tok_h) break;
                ++mlen;
            }

            // Continuation length is capped at 16 while probing. fill_branch does the full scan
            // for the two winners.
            int clen = 0;
            int next0 = -1;
            bool is_periodic = false;
            int period = 0;
            // Periodic tail extrapolation: requires two full matched cycles (mlen >= 2 * period)
            // and an arena tail that matches the history.
            if (is_sess && p >= N - 16 && (N - 1 - p) < lim_draft) {
                period = N - p;
                if (period >= 1 && mlen >= 2 * period &&
                    a[N - 1] == s1 && (period < 2 || (N >= 2 && a[N - 2] == s2))) {
                    bool ok = true;
                    for (int j = 0; j < period; ++j) {
                        int src = p + 1 + j;
                        int nt = (src == N) ? anchor_tok : a[src];
                        if (nt < 0) { ok = false; break; }
                    }
                    // Verify that the arena tail a[N-period+1..N-1] matches hist[H-period+1..H-1].
                    for (int j = 1; ok && j < period; ++j) {
                        if (H - j < 0 || N - j < 0 || a[N - j] != hist[H - j]) ok = false;
                    }
                    if (ok) {
                        clen = (mlen >= 3 * period) ? lim_draft : std::min(lim_draft, mlen * 2);
                        next0 = (p + 1 == N) ? anchor_tok : a[p + 1];
                        is_periodic = true;
                    }
                }
            }
            if (!is_periodic) {
                for (int j = 0; j < probe_clen_lim && (p + 1 + j) < N; ++j) {
                    int nt = a[p + 1 + j];
                    if (nt < 0) break;
                    if (j == 0) next0 = nt;
                    ++clen;
                }
            }
            if (clen == 0 || next0 < 0) return;

            // Cursor affinity bonus, only inside the sentinel-bounded cursor window.
            int cursor_bonus = 0;
            if (cur_doc_beg <= cur_doc_end && p >= cur_doc_beg && p <= cur_doc_end) {
                const int32_t exp_p = cursor_hint + 1;
                if (p == exp_p) {
                    cursor_bonus = 60;
                } else {
                    const int dist = static_cast<int>(std::abs(p - exp_p));
                    cursor_bonus = std::max(18, 36 - dist / 4);
                }
            }
            // Small recency bonus for session matches, worth less than one token of match length.
            int recency_bonus = 0;
            if (is_sess) {
                const int age = (N - 1) - static_cast<int>(p);
                if (age < 8192) recency_bonus = 4;
                else if (age < 32768) recency_bonus = 2;
            }
            const int rank = mlen * 6 + cursor_bonus + (is_sess ? 4 : 0) + recency_bonus;

            // Merge into the candidate list by first continuation token next0. When the list is full, a
            // higher-ranked candidate replaces the lowest-ranked one.
            int slot = -1;
            for (int i = 0; i < nc; ++i) {
                if (cands[i].next0 == next0) { slot = i; break; }
            }
            if (slot < 0) {
                if (nc < MAX_CANDS) {
                    slot = nc++;
                    cands[slot] = Cand{};
                    cands[slot].next0 = next0;
                } else {
                    int worst = 0;
                    for (int i = 1; i < MAX_CANDS; ++i) {
                        if (cands[i].best_rank < cands[worst].best_rank) worst = i;
                    }
                    if (rank > cands[worst].best_rank) {
                        slot = worst;
                        cands[slot] = Cand{};
                        cands[slot].next0 = next0;
                    }
                }
            }
            if (slot >= 0) {
                Cand& c = cands[slot];
                c.count++;
                bool better = (rank > c.best_rank) ||
                              (rank == c.best_rank && mlen > c.best_len) ||
                              (rank == c.best_rank && mlen == c.best_len && clen > c.cont_len);
                if (better) {
                    c.best_len = mlen;
                    c.best_rank = rank;
                    c.best_cursor_bonus = cursor_bonus;
                    c.best_recency_bonus = recency_bonus;
                    c.cont_len = clen;
                    c.best_pos = p;
                    c.best_from_session = is_sess;
                    c.best_periodic = is_periodic;
                    c.best_period = period;
                }
                if (is_sess) c.from_session = true;
            }
        };

        auto probe_arena = [&](const std::vector<int32_t>& arena,
                               const std::vector<Slot8>& tbl3,
                               const std::vector<Slot8>& tbl6,
                               uint32_t mask, bool is_sess) {
            if (arena.empty() || tbl3.empty()) return;
            const int32_t N = static_cast<int32_t>(arena.size());
            const int32_t* a = arena.data();

            // Sentinel-bounded cursor window [cur_doc_beg .. cur_doc_end] around cursor_hint.
            int32_t cur_doc_beg = 1;
            int32_t cur_doc_end = 0; // empty unless cursor_hint is valid and non-sentinel
            if (cursor_hint >= 1 && cursor_hint < N && is_sess == cursor_from_sess && a[cursor_hint] >= 0) {
                cur_doc_end = cursor_hint;
                const int32_t fwd_lim = std::min<int32_t>(N - 1, cursor_hint + 96);
                for (int32_t p = cursor_hint + 1; p <= fwd_lim; ++p) {
                    if (a[p] < 0) break;
                    cur_doc_end = p;
                }
                cur_doc_beg = cursor_hint;
                const int32_t back_lim = std::max<int32_t>(2, cursor_hint - 8);
                for (int32_t p = cursor_hint - 1; p >= back_lim; --p) {
                    if (a[p] < 0) break;
                    cur_doc_beg = p;
                }
                if (cur_doc_beg < 2) cur_doc_beg = 2;
            }

            static constexpr int MAX_SEEN = 48;
            int32_t seen_pos[MAX_SEEN];
            int n_seen = 0;
            auto try_pos = [&](int32_t p) {
                if (p < 2 || p >= N) return;
                for (int s = 0; s < n_seen; ++s) {
                    if (seen_pos[s] == p) return;
                }
                if (n_seen < MAX_SEEN) seen_pos[n_seen++] = p;
                eval_pos(arena, p, is_sess, cur_doc_beg, cur_doc_end);
            };
            // Cursor and local-window probe, inside the sentinel-bounded window.
            if (cur_doc_beg <= cur_doc_end) {
                const int32_t exp_p = cursor_hint + 1;
                if (exp_p >= cur_doc_beg && exp_p <= cur_doc_end &&
                    a[exp_p] == anchor_tok && a[exp_p - 1] == s1 && a[exp_p - 2] == s2) {
                    try_pos(exp_p);
                }
                for (int32_t p = std::max<int32_t>(cur_doc_beg, cursor_hint + 2); p <= cur_doc_end; ++p) {
                    if (a[p] == anchor_tok && a[p - 1] == s1 && a[p - 2] == s2) {
                        try_pos(p);
                        if (n_seen >= 8) break;
                    }
                }
                for (int32_t p = std::min<int32_t>(cur_doc_end, cursor_hint); p >= cur_doc_beg; --p) {
                    if (a[p] == anchor_tok && a[p - 1] == s1 && a[p - 2] == s2) {
                        try_pos(p);
                    }
                }
            }
            // Hash-table probe: 6-gram, then 3-gram.
            auto try_slot = [&](const Slot8& sl) {
                for (int k = 0; k < 8; ++k) {
                    try_pos(sl.p[k]);
                }
            };
            if (has_h6 && !tbl6.empty()) {
                try_slot(tbl6[h6 & mask]);
            }
            try_slot(tbl3[h3 & mask]);
        };

        probe_arena(sess_tokens_, sess_tbl3_, sess_tbl6_, SESS_MASK, true);
        if (!repo_tokens_.empty()) {
            probe_arena(repo_tokens_, repo_tbl3_, repo_tbl6_, REPO_MASK, false);
        }
        if (nc == 0) return res;

        for (int i = 0; i < nc; ++i) {
            Cand& c = cands[i];
            int sc = c.best_len * 6 + c.best_cursor_bonus + (c.best_from_session ? 4 : 0)
                   + c.best_recency_bonus + std::min(c.count, 4) * 2
                   + (c.cont_len >= 4 ? 2 : 0) + (c.cont_len >= 16 ? 2 : 0);
            if (prefer_first >= 0 && c.next0 == prefer_first) sc += 20;
            c.score = sc;
        }

        // Pick the two best candidates. Only they get the full continuation copy.
        int best0 = 0;
        for (int i = 1; i < nc; ++i) {
            if (cands[i].score > cands[best0].score) best0 = i;
        }
        auto fill_branch = [&](SuffixBranch& dst, const Cand& src) {
            const std::vector<int32_t>& arena = src.best_from_session ? sess_tokens_ : repo_tokens_;
            const int N = static_cast<int>(arena.size());
            const int32_t* a = arena.data();
            dst.match_len = src.best_len;
            dst.count = src.count;
            dst.from_session = src.best_from_session;
            dst.best_pos = src.best_pos;
            if (src.best_periodic && src.best_period > 0) {
                dst.cont_len = src.cont_len;
                for (int j = 0; j < src.cont_len; ++j) {
                    int sidx = src.best_pos + 1 + (j % src.best_period);
                    dst.cont[j] = (sidx == N) ? anchor_tok : a[sidx];
                }
            } else {
                int actual_len = 0;
                while (actual_len < lim_draft && (src.best_pos + 1 + actual_len) < N) {
                    const int nt = a[src.best_pos + 1 + actual_len];
                    if (nt < 0) break;
                    dst.cont[actual_len++] = nt;
                }
                dst.cont_len = actual_len;
            }
        };
        fill_branch(res.b[0], cands[best0]);
        res.n_branches = 1;

        int best1 = -1;
        for (int i = 0; i < nc; ++i) {
            if (i == best0) continue;
            if (best1 < 0 || cands[i].score > cands[best1].score) best1 = i;
        }
        if (best1 >= 0) {
            fill_branch(res.b[1], cands[best1]);
            res.n_branches = 2;
        }
        return res;
    }

    // Predictive next-token distribution with Pitman-Yor discounting (default discount_d = 0.75).
    // The query is hist, anchor_tok and an optional virtual_prefix of drafted tokens, so it serves the root
    // (virtual_prefix = nullptr) and nodes deeper in a draft. Returns up to 8 candidates with normalized
    // probabilities and multi-token continuations. Does not allocate on the heap.
    HpypSuffixDist lookup_hpyp_dist(
        const std::vector<int>& hist,
        int anchor_tok,
        const int* virtual_prefix = nullptr,
        int virtual_prefix_len = 0,
        int32_t cursor_hint = -1,
        bool cursor_from_sess = true,
        int max_cont = 16,
        float discount_d = 0.75f
    ) const {
        HpypSuffixDist res; // cont[] is left uninitialized; the scalar fields have default initializers.
        const int H = static_cast<int>(hist.size());
        const int V = (virtual_prefix && virtual_prefix_len > 0) ? virtual_prefix_len : 0;
        const int L_tot = H + 1 + V;
        if (L_tot < 3 || anchor_tok < 0 || max_cont <= 0) return res;

        auto vtok = [&](int idx) -> int {
            if (idx < 0 || idx >= L_tot) return -1;
            if (idx < H) return hist[idx];
            if (idx == H) return anchor_tok;
            return virtual_prefix[idx - H - 1];
        };

        const int q0 = vtok(L_tot - 1);
        const int q1 = vtok(L_tot - 2);
        const int q2 = vtok(L_tot - 3);
        if (q0 < 0 || q1 < 0 || q2 < 0) return res;

        const int lim_cont = std::min(max_cont, HpypSuffixCand::MAX_CONT);
        const int32_t exp_cursor_p = (cursor_hint >= 1) ? (cursor_hint + 1 + V) : -1;

        // Sequential cursor fast path: a match of length >= 16 at the cursor returns a single candidate.
        if (cursor_hint >= 1 && exp_cursor_p >= 2) {
            const std::vector<int32_t>& f_arena = cursor_from_sess ? sess_tokens_ : repo_tokens_;
            const int32_t fN = static_cast<int32_t>(f_arena.size());
            if (exp_cursor_p + 1 < fN && cursor_hint < fN) {
                const int32_t* fa = f_arena.data();
                if (fa[cursor_hint] >= 0 && fa[exp_cursor_p] == q0 &&
                    fa[exp_cursor_p - 1] == q1 && fa[exp_cursor_p - 2] == q2) {
                    const int next0 = fa[exp_cursor_p + 1];
                    if (next0 >= 0) {
                        int mlen = 3;
                        const int max_back = std::min({32, static_cast<int>(exp_cursor_p) + 1, L_tot});
                        while (mlen < max_back) {
                            const int tok_a = fa[exp_cursor_p - mlen];
                            const int tok_q = vtok(L_tot - 1 - mlen);
                            if (tok_a < 0 || tok_q < 0 || tok_a != tok_q) break;
                            ++mlen;
                        }
                        if (mlen >= 16) {
                            int clen = 0;
                            while (clen < lim_cont && (exp_cursor_p + 1 + clen) < fN) {
                                const int nt = fa[exp_cursor_p + 1 + clen];
                                if (nt < 0) break;
                                res.cands[0].cont[clen++] = nt;
                            }
                            if (clen >= std::min(lim_cont, 4)) {
                                res.cands[0].tok = next0;
                                res.cands[0].prob = 1.0f;
                                res.cands[0].count = 1;
                                res.cands[0].match_len = mlen;
                                res.cands[0].best_pos = exp_cursor_p;
                                res.cands[0].from_session = cursor_from_sess;
                                res.cands[0].cont_len = clen;
                                res.n_cands = 1;
                                res.best_match_len = mlen;
                                res.total_count = 1;
                                res.cursor_locked = true;
                                res.from_session = cursor_from_sess;
                                res.best_pos = exp_cursor_p;
                                return res;
                            }
                        }
                    }
                }
            }
        }

        const uint32_t h3 = hash3(q2, q1, q0);
        const bool has_h6 = (L_tot >= 6 && vtok(L_tot - 4) >= 0 && vtok(L_tot - 5) >= 0 && vtok(L_tot - 6) >= 0);
        const uint32_t h6 = has_h6
            ? hash6(vtok(L_tot - 6), vtok(L_tot - 5), vtok(L_tot - 4), q2, q1, q0)
            : 0u;

        struct RawHit {
            int next0;
            int mlen;
            int32_t pos;
            bool is_sess;
            bool is_cursor_exact;
        };
        static constexpr int MAX_HITS = 48;
        RawHit hits[MAX_HITS];
        int n_hits = 0;
        int m_max = 0;

        auto probe_hpyp_arena = [&](const std::vector<int32_t>& arena,
                                    const std::vector<Slot8>& tbl3,
                                    const std::vector<Slot8>& tbl6,
                                    uint32_t mask, bool is_sess) {
            if (arena.empty() || tbl3.empty()) return;
            const int32_t N = static_cast<int32_t>(arena.size());
            const int32_t* a = arena.data();

            int32_t cur_doc_beg = 1;
            int32_t cur_doc_end = 0;
            if (cursor_hint >= 1 && cursor_hint < N && is_sess == cursor_from_sess && a[cursor_hint] >= 0) {
                cur_doc_end = cursor_hint;
                const int32_t fwd_lim = std::min<int32_t>(N - 1, cursor_hint + 96 + V);
                for (int32_t p = cursor_hint + 1; p <= fwd_lim; ++p) {
                    if (a[p] < 0) break;
                    cur_doc_end = p;
                }
                cur_doc_beg = cursor_hint;
                const int32_t back_lim = std::max<int32_t>(2, cursor_hint - 8);
                for (int32_t p = cursor_hint - 1; p >= back_lim; --p) {
                    if (a[p] < 0) break;
                    cur_doc_beg = p;
                }
                if (cur_doc_beg < 2) cur_doc_beg = 2;
            }

            static constexpr int MAX_SEEN = 40;
            int32_t seen_pos[MAX_SEEN];
            int n_seen = 0;
            auto try_pos = [&](int32_t p) {
                if (p < 2 || p + 1 >= N || n_hits >= MAX_HITS) return;
                for (int s = 0; s < n_seen; ++s) {
                    if (seen_pos[s] == p) return;
                }
                if (n_seen < MAX_SEEN) seen_pos[n_seen++] = p;
                if (a[p] != q0 || a[p - 1] != q1 || a[p - 2] != q2) return;
                const int next0 = a[p + 1];
                if (next0 < 0) return;

                int mlen = 3;
                const int max_back = std::min({32, static_cast<int>(p) + 1, L_tot});
                while (mlen < max_back) {
                    const int tok_a = a[p - mlen];
                    const int tok_q = vtok(L_tot - 1 - mlen);
                    if (tok_a < 0 || tok_q < 0 || tok_a != tok_q) break;
                    ++mlen;
                }
                const bool cur_exact = (cur_doc_beg <= cur_doc_end && p == exp_cursor_p &&
                                        p >= cur_doc_beg && p <= cur_doc_end);
                hits[n_hits++] = RawHit{next0, mlen, p, is_sess, cur_exact};
                if (mlen > m_max) m_max = mlen;
            };

            if (cur_doc_beg <= cur_doc_end && exp_cursor_p >= cur_doc_beg && exp_cursor_p <= cur_doc_end) {
                if (a[exp_cursor_p] == q0 && a[exp_cursor_p - 1] == q1 && a[exp_cursor_p - 2] == q2) {
                    try_pos(exp_cursor_p);
                }
            }
            auto try_slot = [&](const Slot8& sl) {
                for (int k = 0; k < 8; ++k) try_pos(sl.p[k]);
            };
            if (has_h6 && !tbl6.empty()) try_slot(tbl6[h6 & mask]);
            try_slot(tbl3[h3 & mask]);
        };

        probe_hpyp_arena(sess_tokens_, sess_tbl3_, sess_tbl6_, SESS_MASK, true);
        if (!repo_tokens_.empty()) {
            probe_hpyp_arena(repo_tokens_, repo_tbl3_, repo_tbl6_, REPO_MASK, false);
        }
        if (n_hits == 0) return res;

        struct Agg {
            int tok = -1;
            float w_count = 0.0f;
            int raw_count = 0;
            int best_mlen = 0;
            int best_rank = -1000000;
            int32_t best_pos = -1;
            bool best_from_sess = false;
            bool cursor_locked = false;
        };
        static constexpr int MAX_AGG = 32;
        Agg aggs[MAX_AGG];
        int n_agg = 0;

        for (int i = 0; i < n_hits; ++i) {
            const RawHit& h = hits[i];
            const float backoff = std::pow(0.5f, static_cast<float>(std::max(0, m_max - h.mlen)) / 3.0f);
            const float w_hit = ((h.is_cursor_exact && h.mlen >= 6) ? 2.0f : 1.0f) * backoff;
            const int rank = h.mlen * 6 + (h.is_cursor_exact ? 60 : 0) + (h.is_sess ? 4 : 0);

            int slot = -1;
            for (int j = 0; j < n_agg; ++j) {
                if (aggs[j].tok == h.next0) { slot = j; break; }
            }
            if (slot < 0) {
                if (n_agg < MAX_AGG) {
                    slot = n_agg++;
                    aggs[slot] = Agg{};
                    aggs[slot].tok = h.next0;
                } else {
                    continue;
                }
            }
            Agg& a = aggs[slot];
            a.w_count += w_hit;
            a.raw_count += 1;
            if (h.is_cursor_exact && h.mlen >= 6) a.cursor_locked = true;
            if (rank > a.best_rank || (rank == a.best_rank && h.mlen > a.best_mlen)) {
                a.best_rank = rank;
                a.best_mlen = h.mlen;
                a.best_pos = h.pos;
                a.best_from_sess = h.is_sess;
            }
        }

        std::sort(aggs, aggs + n_agg, [](const Agg& x, const Agg& y) {
            if (x.w_count != y.w_count) return x.w_count > y.w_count;
            if (x.best_mlen != y.best_mlen) return x.best_mlen > y.best_mlen;
            return x.raw_count > y.raw_count;
        });

        const int K = std::min(n_agg, HpypSuffixDist::MAX_CANDS);
        const float d_py = std::isfinite(discount_d) ? std::clamp(discount_d, 0.0f, 0.95f) : 0.5f;
        float tot_c = 0.0f;
        float tot_disc = 0.0f;
        float base_sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            tot_c += aggs[k].w_count;
            tot_disc += std::min(aggs[k].w_count, d_py);
            base_sum += 1.0f + 0.25f * static_cast<float>(aggs[k].best_mlen);
        }
        if (tot_c <= 1e-12f || base_sum <= 1e-12f) return res;

        float prob_sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            const Agg& ag = aggs[k];
            const float g0 = (1.0f + 0.25f * static_cast<float>(ag.best_mlen)) / base_sum;
            const float disc_k = std::min(ag.w_count, d_py);
            const float pk = ((ag.w_count - disc_k) + tot_disc * g0) / tot_c;
            HpypSuffixCand& dst = res.cands[k];
            dst.tok = ag.tok;
            dst.prob = std::max(pk, 1e-6f);
            dst.count = ag.raw_count;
            dst.match_len = ag.best_mlen;
            dst.best_pos = ag.best_pos;
            dst.from_session = ag.best_from_sess;
            prob_sum += dst.prob;

            const std::vector<int32_t>& arena = ag.best_from_sess ? sess_tokens_ : repo_tokens_;
            const int N = static_cast<int>(arena.size());
            const int32_t* a = arena.data();
            int clen = 0;
            while (clen < lim_cont && (ag.best_pos + 1 + clen) < N) {
                const int nt = a[ag.best_pos + 1 + clen];
                if (nt < 0) break;
                dst.cont[clen++] = nt;
            }
            dst.cont_len = clen;
        }
        for (int k = 0; k < K; ++k) {
            res.cands[k].prob /= prob_sum;
        }

        res.n_cands = K;
        res.best_match_len = m_max;
        res.total_count = n_hits;
        res.cursor_locked = aggs[0].cursor_locked;
        res.from_session = res.cands[0].from_session;
        res.best_pos = res.cands[0].best_pos;
        return res;
    }

private:
    static constexpr size_t DEDUP_BLOCK = 4096u;
    static constexpr size_t MAX_INDEXED_BLOCKS = 128u;

    static inline uint64_t hash_span(const int* toks, size_t n) {
        uint64_t h = 14695981039346656037ull ^ static_cast<uint64_t>(n);
        for (size_t i = 0; i < n; ++i) {
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(toks[i]));
            h *= 1099511628211ull;
        }
        return h;
    }

    static inline uint64_t hash_block(const int* toks, size_t n) {
        uint64_t h = 0xCBF29CE484222325ull ^ (static_cast<uint64_t>(n) * 0x9E3779B97F4A7C15ull);
        for (size_t i = 0; i < n; ++i) {
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(toks[i]));
            h *= 1099511628211ull;
        }
        return h;
    }

    bool has_indexed_block(uint64_t bh) const {
        for (size_t i = 0; i < indexed_block_count_; ++i) {
            if (indexed_blocks_[i] == bh) return true;
        }
        return false;
    }

    void record_indexed_block(uint64_t bh) {
        if (has_indexed_block(bh)) return;
        if (indexed_block_count_ < MAX_INDEXED_BLOCKS) {
            indexed_blocks_[indexed_block_count_++] = bh;
        } else {
            indexed_blocks_[indexed_block_cursor_] = bh;
            indexed_block_cursor_ = (indexed_block_cursor_ + 1u) % MAX_INDEXED_BLOCKS;
        }
    }

    void record_indexed_prefix(size_t len, uint64_t h) {
        if (indexed_prefix_count_ < MAX_INDEXED_PREFIXES) {
            indexed_prefixes_[indexed_prefix_count_++] = {len, h};
        } else {
            indexed_prefixes_[indexed_prefix_cursor_] = {len, h};
            indexed_prefix_cursor_ = (indexed_prefix_cursor_ + 1u) % MAX_INDEXED_PREFIXES;
        }
    }

    void compact_session() {
        size_t keep = std::min(KEEP_SESSION_TOKENS, sess_tokens_.size());
        size_t drop = sess_tokens_.size() - keep;
        sess_tokens_.erase(sess_tokens_.begin(), sess_tokens_.begin() + static_cast<std::ptrdiff_t>(drop));
        std::fill(sess_tbl3_.begin(), sess_tbl3_.end(), Slot8{});
        std::fill(sess_tbl6_.begin(), sess_tbl6_.end(), Slot8{});
        ++compact_epoch_;
        last_compact_drop_ = drop;
        indexed_prefix_count_ = 0;
        indexed_prefix_cursor_ = 0;
        indexed_block_count_ = 0;
        indexed_block_cursor_ = 0;
        for (int32_t i = 0; i < static_cast<int32_t>(sess_tokens_.size()); ++i) {
            int t2 = sess_tokens_[i];
            if (i >= 2) {
                int t0 = sess_tokens_[i - 2], t1 = sess_tokens_[i - 1];
                if (t0 >= 0 && t1 >= 0 && t2 >= 0) {
                    sess_tbl3_[hash3(t0, t1, t2) & SESS_MASK].push(i);
                    if (i >= 5) {
                        int p0 = sess_tokens_[i - 5], p1 = sess_tokens_[i - 4], p2 = sess_tokens_[i - 3];
                        if (p0 >= 0 && p1 >= 0 && p2 >= 0) {
                            sess_tbl6_[hash6(p0, p1, p2, t0, t1, t2) & SESS_MASK].push(i);
                        }
                    }
                }
            }
        }
    }

    struct IndexedPrefixSig {
        size_t len = 0;
        uint64_t hash = 0;
    };
    static constexpr size_t MAX_INDEXED_PREFIXES = 8u;
    IndexedPrefixSig indexed_prefixes_[MAX_INDEXED_PREFIXES]{};
    size_t indexed_prefix_count_ = 0;
    size_t indexed_prefix_cursor_ = 0;
    uint64_t indexed_blocks_[MAX_INDEXED_BLOCKS]{};
    size_t indexed_block_count_ = 0;
    size_t indexed_block_cursor_ = 0;
    uint64_t compact_epoch_ = 0;
    size_t last_compact_drop_ = 0;

    std::vector<int32_t> sess_tokens_;
    std::vector<int32_t> repo_tokens_;
    std::vector<Slot8> sess_tbl3_;
    std::vector<Slot8> sess_tbl6_;
    std::vector<Slot8> repo_tbl3_;
    std::vector<Slot8> repo_tbl6_;
};

} // namespace mi
