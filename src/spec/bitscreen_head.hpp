#pragma once

#include <algorithm>
#include <cstdint>

namespace mi::spec {

// Unified BitScreen draft-head policy shared across P=1 (MTP) and P=1..8 (DFlash 2).
struct BitScreenHeadConfig {
    bool     enabled       = false;
    int      mode          = 1;      // 0=Q4 exact, 1=auto (exact Q4 small_vocab, BitScreen full vocab), 2=always BitScreen
    uint32_t max_batch_p   = 8u;     // P in [1..8]
    uint32_t vocab_size    = 0u;
    uint32_t small_vocab   = 0u;
    uint32_t extra_cands   = 0u;
    uint32_t extra_small   = 0u;
    uint64_t n_seen        = 0u;
    uint64_t n_high        = 0u;

    void note_tokens(const int* toks, size_t n, uint32_t normal_vocab, uint32_t normal_small) noexcept {
        const uint32_t lim = (enabled && mode == 2) ? vocab_size : normal_vocab;
        const uint32_t thr = (enabled && mode == 2) ? small_vocab : normal_small;
        if (thr == 0u || toks == nullptr) return;
        for (size_t i = 0; i < n; ++i) {
            if (toks[i] >= 0 && static_cast<uint32_t>(toks[i]) < lim) {
                ++n_seen;
                n_high += (static_cast<uint32_t>(toks[i]) >= thr) ? 1u : 0u;
            }
        }
    }

    bool use_small_q4(uint32_t normal_small, uint32_t normal_rows, bool has_row_map) const noexcept {
        return normal_small != 0u && normal_rows != 0u && has_row_map && (n_high * 64u <= n_seen);
    }

    bool use_small_bitscreen(bool has_small_weights) const noexcept {
        return enabled && small_vocab != 0u && has_small_weights && (n_high * 64u <= n_seen);
    }

    static uint32_t clamp_batch_p(uint32_t p) noexcept {
        return std::clamp(p, 1u, 8u);
    }
};

} // namespace mi::spec
