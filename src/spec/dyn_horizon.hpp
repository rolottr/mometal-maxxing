#pragma once

#include <algorithm>
#include <cstring>
#include <cstdlib>

namespace mi::spec {

// Bayes-optimal dimensionless dynamic verify horizon planner (100% lossless & deterministic).
// By dimensional analysis, argmax_k (1 + sum S_j) / (T_draft + T_verify(k+1)) depends only on the
// dimensionless architecture ratios rho_draft = T_draft / T_verify(8) and scale(M) = T_verify(M) / T_verify(8),
// making it hardware-invariant (M1-M5) and free of wall-clock jitter across seeded runs.
struct DynHorizon {
    static constexpr int kBins = 16;

    bool  enabled = true;
    int   bin_power = 1;       // 1 = linear (g64 default), 2 = c^2, 3 = c^3
    float cal_acc[kBins] = {};
    float cal_tot[kBins] = {};
    float prior_weight = 4.0f;
    float obs_decay = 0.96f;
    float rho_draft = 0.095f;  // dimensionless T_draft / T_verify(8)
    float scale_lut[9] = {0.0f, 0.420f, 0.517f, 0.602f, 0.681f, 0.757f, 0.830f, 0.901f, 1.000f};
    // Measured fused M=9..16 verify cost ratios T_verify(M) / T_verify(8) on Qwen4 Q4_g32 + BF16/Q8 HC + Q8 head,
    // fused M=17..32 ratios (when kDecodeRows >= 32), and measured unfused M=17..32 cliff (when kDecodeRows == 16).
    float scale_lut_hi[8]  = {1.218f, 1.293f, 1.350f, 1.400f, 1.445f, 1.489f, 1.545f, 1.598f};
    float scale_lut_32[16] = {
        1.656f, 1.714f, 1.772f, 1.830f, 1.888f, 1.946f, 2.004f, 2.062f,
        2.120f, 2.178f, 2.236f, 2.294f, 2.352f, 2.410f, 2.468f, 2.526f
    };
    float scale_lut_32_unfused[16] = {
        2.820f, 2.910f, 2.990f, 3.065f, 3.135f, 3.205f, 3.275f, 3.340f,
        3.430f, 3.515f, 3.600f, 3.685f, 3.770f, 3.855f, 3.940f, 4.020f
    };

    float scale_m(int m) const noexcept {
        return scale_lut[std::clamp(m, 1, 8)];
    }

    float scale_m16(int m) const noexcept {
        if (m <= 8) return scale_lut[std::clamp(m, 1, 8)];
        return scale_lut_hi[std::clamp(m, 9, 16) - 9];
    }

    float scale_m32(int m) const noexcept {
        if (m <= 8) return scale_lut[std::clamp(m, 1, 8)];
        if (m <= 16) return scale_lut_hi[m - 9];
        return scale_lut_32[std::clamp(m, 17, 32) - 17];
    }

    float scale_m32_cap(int m, int decode_cap = 32) const noexcept {
        if (m <= 8) return scale_lut[std::clamp(m, 1, 8)];
        if (m <= 16) return scale_lut_hi[m - 9];
        const int idx = std::clamp(m, 17, 32) - 17;
        return (decode_cap >= 32) ? scale_lut_32[idx] : scale_lut_32_unfused[idx];
    }

    void init_priors(int n_visits, int n_layers, const char* env_toggle = "MOMETAL_QWEN4_DYN_M") {
        const char* e = env_toggle ? std::getenv(env_toggle) : nullptr;
        enabled = (e == nullptr || std::strcmp(e, "0") != 0);
        const float visit_ratio = float(std::max(n_visits, n_layers)) / float(std::max(n_layers, 1));
        rho_draft = 0.095f / visit_ratio;
        bin_power = 1;
        prior_weight = 4.0f;
        obs_decay = 0.96f;
        reset_cal();
    }

    void set_dense_profile() noexcept {
        // Dense models (e.g. Qwen3.8-27B) have flatter M=1..8 verify cost scaling than MoE.
        static constexpr float kDense[9] = {0.0f, 0.76f, 0.80f, 0.84f, 0.88f, 0.91f, 0.94f, 0.97f, 1.00f};
        for (int i = 0; i <= 8; ++i) scale_lut[i] = kDense[i];
    }

    void set_profile(const float lut[9], float draft_ratio, int n_visits = 1, int n_layers = 1) noexcept {
        const float visit_ratio = float(std::max(n_visits, n_layers)) / float(std::max(n_layers, 1));
        rho_draft = draft_ratio / visit_ratio;
        for (int i = 0; i <= 8; ++i) scale_lut[i] = lut[i];
    }

    void set_qwen4_g32_profile(int n_visits = 1, int n_layers = 1) noexcept {
        // Calibrated for Qwen4 Q4_g32 + BF16 HyperConnections + Q8_g32 lm_head:
        // higher fixed per-step dense/HC/head bytes flatten T_verify(M)/T_verify(8) vs uniform Q4_g64,
        // and convex c^3 binning resolves the steep 0.90..1.00 DFlash2 acceptance cliff without
        // overestimating mid-confidence [0.40..0.90] survival.
        static constexpr float kQwen4G32[9] = {
            0.0f, 0.559f, 0.682f, 0.753f, 0.820f, 0.866f, 0.912f, 0.951f, 1.000f
        };
        set_profile(kQwen4G32, 0.085f, n_visits, n_layers);
        bin_power = 3;
        prior_weight = 2.0f;
        obs_decay = 0.94f;
        reset_cal();
    }

    void reset_cal() noexcept {
        for (int b = 0; b < kBins; ++b) {
            const float u = (b + 0.5f) / float(kBins);
            const float p0 = (bin_power > 1) ? (0.14f + 0.78f * u) : (0.18f + 0.74f * u);
            cal_acc[b] = prior_weight * p0;
            cal_tot[b] = prior_weight;
        }
    }

    static int bin_of(float conf, int power = 1) noexcept {
        const float c = std::clamp(conf, 0.0f, 0.9999f);
        const float u = (power == 3) ? (c * c * c) : ((power == 2) ? (c * c) : c);
        const int b = static_cast<int>(u * kBins);
        return std::clamp(b, 0, kBins - 1);
    }

    float prob_of_conf(float conf) const noexcept {
        const int b = bin_of(conf, bin_power);
        return std::clamp(cal_acc[b] / std::max(cal_tot[b], 1e-4f), 0.02f, 0.99f);
    }

    int choose_k(int max_k, const float* confs) const noexcept {
        if (!enabled || max_k <= 1 || confs == nullptr) return max_k;
        float S = 1.0f;
        float exp_tok = 1.0f;
        int best_k = 1;
        float best_rate = -1.0f;
        const int lim = std::min(max_k, 7);
        for (int k = 1; k <= lim; ++k) {
            const float p = prob_of_conf(confs[k - 1]);
            S *= p;
            exp_tok += S;
            const float rate = exp_tok / (rho_draft + scale_m(k + 1));
            if (rate > best_rate) {
                best_rate = rate;
                best_k = k;
            }
        }
        return best_k;
    }

    void observe(int k_ver, int n_acc, const float* confs) noexcept {
        if (confs == nullptr) return;
        const int n_obs = std::min(k_ver, n_acc + 1);
        for (int j = 0; j < n_obs; ++j) {
            const int b = bin_of(confs[j], bin_power);
            const float y = (j < n_acc) ? 1.0f : 0.0f;
            cal_acc[b] = cal_acc[b] * obs_decay + y;
            cal_tot[b] = cal_tot[b] * obs_decay + 1.0f;
        }
    }
};

} // namespace mi::spec
