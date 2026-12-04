// Kernel generator templates and host hash of the Qwen4 n-gram per-layer embedding. See kgen_ple.hpp.
#include "kgen_ple.hpp"
#include "kgen_rows.hpp"
#include "kgen_util.hpp"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <utility>

namespace kgen {
using namespace kgen::util;

// ------------------------------------------------------------------------------------------------ host: n-gram hash
namespace {
constexpr uint64_t kGamma = 0x9E3779B97F4A7C15ull;
constexpr uint64_t kM1 = 0xBF58476D1CE4E5B9ull, kM2 = 0x94D049BB133111EBull;
constexpr uint64_t kPrime1 = 10007ull;   // layers.py _PRIME_1: the per-layer seed step
}  // namespace

uint64_t ple_splitmix64(uint64_t v) {   // Python's `& _MASK64` after each step is uint64 wraparound
    v = v + kGamma;
    v = (v ^ (v >> 30)) * kM1;
    v = (v ^ (v >> 27)) * kM2;
    return v ^ (v >> 31);
}

bool ple_is_prime(uint64_t v) {
    if (v < 2) return false;
    if (v % 2 == 0) return v == 2;
    for (uint64_t d = 3; d * d <= v; d += 2)
        if (v % d == 0) return false;
    return true;
}

uint64_t ple_nth_prime_after(uint64_t start, uint32_t count) {
    uint64_t p = start;
    for (uint32_t i = 0; i < count; ++i) {
        p += 1;
        while (!ple_is_prime(p)) p += 1;
    }
    return p;
}

std::vector<uint64_t> ple_ngram_multipliers(uint64_t vocab_size, uint32_t ngram_size, uint64_t seed) {
    const uint64_t i63 = (1ull << 63) - 1ull;
    uint64_t half = i63 / (vocab_size > 0 ? vocab_size : 1ull) / 2ull;
    if (half < 1) half = 1;
    std::vector<uint64_t> m(ngram_size);
    for (uint32_t i = 0; i < ngram_size; ++i) m[i] = 2ull * (ple_splitmix64(seed + kGamma * (i + 1ull)) % half) + 1ull;
    return m;
}

PleHash::PleHash(const PleHashConfig& c) : cfg(c) {
    if (c.ngram_size < 2 || c.heads_per_ngram < 1 || c.vocab_size < 1) throw std::invalid_argument("PleHash: bad n-gram config");
    heads = (c.ngram_size - 1) * c.heads_per_ngram;
    uint64_t total = 0;
    for (uint32_t h = 0; h < heads; ++h) {
        const uint32_t g = c.ple_index * heads + h;
        const uint64_t s = ple_nth_prime_after(c.ngram_vocab_size_base - 1, g + 1);
        sizes.push_back(s);
        offsets.push_back(total);
        total += s;
    }
    mults = ple_ngram_multipliers(c.vocab_size, c.ngram_size, c.seed + kPrime1 * c.ple_index);
}

void PleHash::rows(const int32_t* tokens, uint32_t M, std::vector<int64_t>& hist, uint32_t* rows_out) const {
    const uint32_t n = cfg.ngram_size, hpn = cfg.heads_per_ngram;
    const int64_t eos = cfg.eos;
    if (hist.size() != n - 1) throw std::invalid_argument("PleHash::rows: history must hold ngram_size - 1 tokens");
    for (uint32_t m = 0; m < M; ++m)
        if (tokens[m] < 0 || static_cast<uint64_t>(tokens[m]) >= cfg.vocab_size)
            throw std::invalid_argument("PleHash::rows: token " + std::to_string(tokens[m]) + " outside the vocabulary");
    std::vector<int64_t> win(hist);   // the n - 1 tokens before, then the M new ones
    win.insert(win.end(), tokens, tokens + M);
    std::vector<int64_t> t(n);
    for (uint32_t m = 0; m < M; ++m) {
        const size_t cur = n - 1 + m;
        t[0] = win[cur];
        t[1] = win[cur - 1];
        for (uint32_t s = 2; s < n; ++s) t[s] = (t[s - 1] == eos) ? eos : win[cur - s];   // older tokens past an EOS read as EOS
        uint64_t mixed = static_cast<uint64_t>(t[0]) * mults[0];
        for (uint32_t s = 1; s < n; ++s) {   // step s hashes the (s + 1)-gram
            mixed ^= static_cast<uint64_t>(t[s]) * mults[s];
            for (uint32_t j = 0; j < hpn; ++j) {
                const uint32_t h = (s - 1) * hpn + j;
                rows_out[static_cast<size_t>(h) * M + m] = static_cast<uint32_t>(mixed % sizes[h]);
            }
        }
    }
    hist.assign(win.end() - (n - 1), win.end());
}

// ------------------------------------------------------------------------------------------------ GPU kernels
std::string ple_helpers() {
    return "struct PleRt { uint M; float eps; uint state_valid; uint pad; };\n";
}

std::string ple_gate(const std::string& name, uint32_t D, uint32_t HC) {
    const uint32_t TG = PLE_GATE_TG;
    check(D % (4 * TG) == 0 && HC >= 1, "ple_gate");
    char sqrt_d[32];
    std::snprintf(sqrt_d, sizeof(sqrt_d), "%.9e", static_cast<double>(static_cast<float>(std::sqrt(static_cast<double>(D)))));
    return F(R"K(kernel void $(device float* K [[buffer(0)]], const device float* V [[buffer(1)]], const device float* H [[buffer(2)]],
    const device float* WK [[buffer(3)]], const device float* WQ [[buffer(4)]], const device float* WC [[buffer(5)]],
    device float* SIG [[buffer(6)]], constant PleRt& p [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = $u, HC = $u, TG = $u, NSG = TG / 32u, NV = D / (4u * TG);
    const uint m = tg / HC, s = tg - m * HC;
    if (m >= p.M) return;
    device float4* k4 = (device float4*)(K + (ulong)tg * D);
    const device float4* h4 = (const device float4*)(H + (ulong)tg * D);
    const device float4* v4 = (const device float4*)(V + (ulong)m * D);
    const device float4* wk4 = (const device float4*)(WK + s * D);
    const device float4* wq4 = (const device float4*)(WQ + s * D);
    const device float4* wc4 = (const device float4*)(WC + s * D);
    threadgroup float red[4][NSG];
    // key . query = (sum of k * wk * q * wq) * rsqrt(mean k^2 + eps) * rsqrt(mean q^2 + eps)
    float skk = 0.0f, sqq = 0.0f, skq = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < NV; ++j) {
        const uint i = j * TG + tid;
        const float4 k = k4[i], q = h4[i];
        skk += dot(k, k);
        sqq += dot(q, q);
        skq += dot(k * wk4[i], q * wq4[i]);
    }
    skk = simd_sum(skk); sqq = simd_sum(sqq); skq = simd_sum(skq);
    if (lane == 0u) { red[0][sg] = skk; red[1][sg] = sqq; red[2][sg] = skq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tk = 0.0f, tq = 0.0f, tkq = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < NSG; ++j) { tk += red[0][j]; tq += red[1][j]; tkq += red[2][j]; }
    const float rk = rsqrt(tk / float(D) + p.eps), rq = rsqrt(tq / float(D) + p.eps);
    const float g = (tkq * rk * rq) / $f;
    const float sgm = sigmoid(sign(g) * sqrt(max(fabs(g), 1e-6f)));
    // gated = sigmoid(gate) * value; the conv input is RMSNorm(gated) * wc, written over this (row, stream) of K.
    float4 gv[NV];
    float sgg = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < NV; ++j) {
        const uint i = j * TG + tid;
        gv[j] = sgm * v4[i];
        sgg += dot(gv[j], gv[j]);
    }
    sgg = simd_sum(sgg);
    if (lane == 0u) red[3][sg] = sgg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tg2 = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < NSG; ++j) tg2 += red[3][j];
    const float rc = rsqrt(tg2 / float(D) + p.eps);
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < NV; ++j) {
        const uint i = j * TG + tid;
        k4[i] = gv[j] * rc * wc4[i];
    }
    if (tid == 0u) SIG[tg] = sgm;
})K",
             name, D, HC, TG, sqrt_d);
}

std::string ple_conv(const std::string& name, uint32_t D, uint32_t HC, uint32_t taps, uint32_t dil) {
    check(taps >= 1 && dil >= 1 && (HC * D) % PLE_CONV_TG == 0, "ple_conv");
    return F(R"K(kernel void $(device float* H [[buffer(0)]], const device float* NC [[buffer(1)]], const device float* V [[buffer(2)]],
    const device float* SIG [[buffer(3)]], const device float* CW [[buffer(4)]], const device float* ST_IN [[buffer(5)]],
    device float* ST_OUT [[buffer(6)]], constant PleRt& p [[buffer(7)]], uint2 gid [[thread_position_in_grid]]) {
    constexpr uint D = $u, HC = $u, C = HC * D, TAPS = $u, DIL = $u, NS = (TAPS - 1u) * DIL;
    const uint c = gid.x, r = gid.y;
    if (c >= C) return;
    if (r < p.M) {
        // full = [state (NS rows); NC (M rows)]; output row r reads full rows r, r + DIL, ..., r + NS.
        float acc = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < TAPS; ++j) {
            const uint f = r + j * DIL;
            const float x = (f >= NS) ? NC[(ulong)(f - NS) * C + c] : ((p.state_valid != 0u) ? ST_IN[(ulong)f * C + c] : 0.0f);
            acc = fma(CW[c * TAPS + j], x, acc);
        }
        const uint s = c / D, d = c - s * D;
        const float gated = SIG[r * HC + s] * V[(ulong)r * D + d];
        const ulong o = (ulong)r * C + c;
        H[o] = H[o] + (gated + silu(acc));
    } else if (r < p.M + NS) {
        // new state row r - M = full row r
        const float x = (r >= NS) ? NC[(ulong)(r - NS) * C + c] : ((p.state_valid != 0u) ? ST_IN[(ulong)r * C + c] : 0.0f);
        ST_OUT[(ulong)(r - p.M) * C + c] = x;
    }
})K",
             name, D, HC, taps, dil);
}

std::string ple_name(int role, const PleShape& s) {
    const uint32_t NK = s.HC * s.D, NV = s.D;
    switch (role) {
        case PL_KEY1: return F("ple_key_r1_$x$", NK, s.E);
        case PL_KEY2: return F("ple_key_r2_$x$", NK, s.E);
        case PL_KEY3: return F("ple_key_r3_$x$", NK, s.E);
        case PL_KEY4: return F("ple_key_r4_$x$", NK, s.E);
        case PL_KEYT: return F("ple_key_t64_$x$_$", NK, s.E, s.key_a16 ? "a16" : "u");
        case PL_VAL1: return F("ple_val_r1_$x$", NV, s.E);
        case PL_VAL2: return F("ple_val_r2_$x$", NV, s.E);
        case PL_VAL3: return F("ple_val_r3_$x$", NV, s.E);
        case PL_VAL4: return F("ple_val_r4_$x$", NV, s.E);
        case PL_VALT: return F("ple_val_t64_$x$_$", NV, s.E, s.val_a16 ? "a16" : "u");
        case PL_GATE: return F("ple_gate_$x$", s.HC, s.D);
        case PL_CONV: return F("ple_conv_$x$_k$d$", s.HC, s.D, s.taps, s.dil);
        case PL_KEYR: return F("ple_key_rows$_$x$", PLE_ROWS_MR, NK, s.E);
        case PL_VALR: return F("ple_val_rows$_$x$", PLE_ROWS_MR, NV, s.E);
        case PL_KEYR1: return F("ple_key_rows1_$x$", NK, s.E);
        case PL_VALR1: return F("ple_val_rows1_$x$", NV, s.E);
        default: throw std::invalid_argument("ple_name: bad role");
    }
}

bool ple_supported(const PleShape& s, std::string* why_not) {
    auto no = [&](const char* w) { if (why_not) *why_not = w; return false; };
    if (s.D == 0 || s.HC == 0 || s.E == 0) return no("zero dimension");
    if (s.D % (4 * PLE_GATE_TG) != 0) return no("D must be a multiple of 4 * PLE_GATE_TG (gate kernel)");
    if ((s.HC * s.D) % PLE_CONV_TG != 0) return no("HC * D must be a multiple of PLE_CONV_TG (conv kernel)");
    if (s.E % 64 != 0) return no("E must be a multiple of 64 (Q4 g64 projections)");
    if (s.D % 64 != 0) return no("D must be a multiple of 64 (64-row tiles)");
    if (s.taps < 1 || s.dil < 1) return no("conv taps and dilation must be >= 1");
    return true;
}

Library ple_library(const PleShape& s, std::string* why_not) {
    if (!ple_supported(s, why_not)) return {};
    const uint32_t NK = s.HC * s.D, NV = s.D, K = s.E;
    std::vector<std::pair<int, std::string>> ks;
    auto put = [&](int role, std::string code) { ks.emplace_back(role, std::move(code)); };
    put(PL_KEY1, gemv1(ple_name(PL_KEY1, s), NK, K, 1, 1, "store"));
    put(PL_KEY2, gemv_mr(ple_name(PL_KEY2, s), NK, K, 2, 2, 1, false, 1, "store"));
    put(PL_KEY3, gemv_mr(ple_name(PL_KEY3, s), NK, K, 3, 2, 1, false, 1, "store"));
    put(PL_KEY4, gemv_mr(ple_name(PL_KEY4, s), NK, K, 4, 2, 1, false, 1, "store"));
    put(PL_KEYT, tiled_q4(ple_name(PL_KEYT, s), NK, K, 64, 1, "store", s.key_a16));
    put(PL_VAL1, gemv1(ple_name(PL_VAL1, s), NV, K, 1, 1, "store"));
    put(PL_VAL2, gemv_mr(ple_name(PL_VAL2, s), NV, K, 2, 2, 1, false, 1, "store"));
    put(PL_VAL3, gemv_mr(ple_name(PL_VAL3, s), NV, K, 3, 2, 1, false, 1, "store"));
    put(PL_VAL4, gemv_mr(ple_name(PL_VAL4, s), NV, K, 4, 2, 1, false, 1, "store"));
    put(PL_VALT, tiled_q4(ple_name(PL_VALT, s), NV, K, 64, 1, "store", s.val_a16));
    put(PL_GATE, ple_gate(ple_name(PL_GATE, s), s.D, s.HC));
    put(PL_CONV, ple_conv(ple_name(PL_CONV, s), s.D, s.HC, s.taps, s.dil));
    put(PL_KEYR, gemv_rows(ple_name(PL_KEYR, s), NK, K, PLE_ROWS_MR, "store"));
    put(PL_VALR, gemv_rows(ple_name(PL_VALR, s), NV, K, PLE_ROWS_MR, "store"));
    put(PL_KEYR1, gemv_rows(ple_name(PL_KEYR1, s), NK, K, 1, "store"));
    put(PL_VALR1, gemv_rows(ple_name(PL_VALR1, s), NV, K, 1, "store"));
    Library out;
    std::vector<std::string> parts{prelude(), gemv_helpers(), tiled_helpers(), ple_helpers()};
    for (auto& [role, code] : ks) {
        parts.push_back(std::move(code));
        out.kernels.push_back(ple_name(role, s));
    }
    out.source = join(parts, "\n\n") + "\n";
    return out;
}

}  // namespace kgen
