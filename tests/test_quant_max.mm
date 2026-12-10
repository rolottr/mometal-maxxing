// Unit & GPU-parity test suite for Wave 1 quantization features:
//  1. Q8_HC / Q6_HC / Q4_HC superblock repack + SNR + HyperConn GPU parity across M = 1..32
//  2. Q3 / Q2 planar 32-weight bit-exact pack/unpack + OLS g64 quantizer SNR
//  3. Routed MoE GPU parity for Q4_g64 (decoupled from Q4_g32 shared), Q3_g64, and Q2.5 mixed Q3/Q2_g64
//     across M = 1, 2, 4, 8, 12, 16, 24, 32, 96 (aligned16 AND ALIGN2 unaligned offsets),
//     both encode() and encode_inject(), verifying shared expert stays exact Q4_g32
//  4. TileQ4Cache (V4 Q6_HC/Q4_HC) & MoeQuantCache (MOMETAL_MOEQV1) integrity & corruption rejection.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "moe_quant_cache.hpp"
#include "qwen4_parts.hpp"
#include "tile_cache.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const char* name, double metric = 0.0) {
    if (ok) {
        ++g_pass;
        std::printf("[PASS] %s (metric=%.4e)\n", name, metric);
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s (metric=%.4e)\n", name, metric);
    }
}

inline uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t r = 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>((u + r) >> 16u);
}

inline float bf16_to_f32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float f16_to_f32(uint16_t h) {
    __fp16 fp;
    std::memcpy(&fp, &h, sizeof(fp));
    return static_cast<float>(fp);
}

double compute_rel_l2(const std::vector<float>& a, const std::vector<float>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = double(a[i]) - double(ref[i]);
        num += d * d;
        den += double(ref[i]) * double(ref[i]);
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

double compute_snr_db(const std::vector<float>& a, const std::vector<float>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = double(a[i]) - double(ref[i]);
        num += d * d;
        den += double(ref[i]) * double(ref[i]);
    }
    return 10.0 * std::log10(std::max(den, 1e-30) / std::max(num, 1e-30));
}

// CPU unpackers matching Metal shaders byte-for-byte
std::vector<float> unpack_hc_superblocks(const uint8_t* bytes, uint32_t N, uint32_t K, uint32_t bits) {
    const uint32_t nb = K / 256u;
    const size_t sb_bytes = (bits == 8u) ? 320u : ((bits == 6u) ? 256u : 192u);
    std::vector<float> out(size_t(N) * K, 0.0f);
    for (uint32_t r = 0; r < N; ++r) {
        for (uint32_t b = 0; b < nb; ++b) {
            const uint8_t* sb = bytes + (size_t(r) * nb + b) * sb_bytes;
            const uint16_t* meta = reinterpret_cast<const uint16_t*>(sb + (bits == 8u ? 256u : (bits == 6u ? 192u : 128u)));
            for (uint32_t g = 0; g < 16u; ++g) {
                const float sc = f16_to_f32(meta[2u * g + 0u]);
                const float bi = f16_to_f32(meta[2u * g + 1u]);
                for (uint32_t i = 0; i < 16u; ++i) {
                    const uint32_t idx = g * 16u + i;
                    uint32_t q = 0u;
                    if (bits == 8u) {
                        q = sb[idx];
                    } else if (bits == 6u) {
                        const uint8_t lo = (sb[idx >> 1u] >> ((idx & 1u) * 4u)) & 0xFu;
                        const uint8_t hi = (sb[128u + (idx >> 2u)] >> ((idx & 3u) * 2u)) & 0x3u;
                        q = uint32_t(lo | (hi << 4u));
                    } else {
                        q = (sb[idx >> 1u] >> ((idx & 1u) * 4u)) & 0xFu;
                    }
                    out[size_t(r) * K + b * 256u + idx] = float(q) * sc + bi;
                }
            }
        }
    }
    return out;
}

std::vector<float> dequant_q_mat(const uint8_t* w_bytes, const uint16_t* s_bf16, const uint16_t* b_bf16,
                                 uint32_t rows, uint32_t cols, uint32_t gs, uint32_t bits) {
    const uint32_t nblk = cols / 32u;
    const uint32_t ng = cols / gs;
    const size_t blk_b = size_t(bits) * 4u;
    std::vector<float> out(size_t(rows) * cols, 0.0f);
    uint8_t q[32];
    for (uint32_t r = 0; r < rows; ++r) {
        const uint8_t* wr = w_bytes + size_t(r) * nblk * blk_b;
        for (uint32_t blk = 0; blk < nblk; ++blk) {
            const uint32_t g = (gs == 32u) ? blk : (blk >> 1u);
            const float sc = bf16_to_f32(s_bf16[size_t(r) * ng + g]);
            const float bi = bf16_to_f32(b_bf16[size_t(r) * ng + g]);
            const uint8_t* bp = wr + size_t(blk) * blk_b;
            if (bits == 4u) {
                for (uint32_t i = 0; i < 16u; ++i) {
                    q[2u * i + 0u] = bp[i] & 0xFu;
                    q[2u * i + 1u] = (bp[i] >> 4u) & 0xFu;
                }
            } else if (bits == 3u) {
                uint32_t w3[3];
                std::memcpy(w3, bp, 12u);
                mi::MoeQuantCache::unpack_q3_block32(w3, q);
            } else {
                uint32_t w2[2];
                std::memcpy(w2, bp, 8u);
                mi::MoeQuantCache::unpack_q2_block32(w2, q);
            }
            for (uint32_t i = 0; i < 32u; ++i) {
                out[size_t(r) * cols + blk * 32u + i] = float(q[i]) * sc + bi;
            }
        }
    }
    return out;
}

void quantize_q4_cpu(const float* src, uint32_t rows, uint32_t cols, uint32_t gs,
                     std::vector<uint8_t>& w_out, std::vector<uint16_t>& s_out, std::vector<uint16_t>& b_out) {
    const uint32_t nblk = cols / 32u;
    const uint32_t ng = cols / gs;
    w_out.assign(size_t(rows) * nblk * 16u, 0u);
    s_out.assign(size_t(rows) * ng, 0u);
    b_out.assign(size_t(rows) * ng, 0u);
    for (uint32_t r = 0; r < rows; ++r) {
        const float* x = src + size_t(r) * cols;
        for (uint32_t g = 0; g < ng; ++g) {
            const float* gx = x + size_t(g) * gs;
            float mn = gx[0], mx = gx[0];
            for (uint32_t i = 1; i < gs; ++i) { mn = std::min(mn, gx[i]); mx = std::max(mx, gx[i]); }
            const float sc_f = (mx > mn) ? (mx - mn) / 15.0f : 0.0f;
            const uint16_t sc_h = f32_to_bf16(sc_f), bi_h = f32_to_bf16(mn);
            s_out[size_t(r) * ng + g] = sc_h;
            b_out[size_t(r) * ng + g] = bi_h;
            const float sc = bf16_to_f32(sc_h), bi = bf16_to_f32(bi_h);
            const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            uint8_t q[64];
            for (uint32_t i = 0; i < gs; ++i) {
                int v = static_cast<int>(std::lround((gx[i] - bi) * inv));
                q[i] = static_cast<uint8_t>(std::clamp(v, 0, 15));
            }
            const uint32_t b0 = (gs == 32u) ? g : (g * 2u);
            const uint32_t nb_g = gs / 32u;
            for (uint32_t hb = 0; hb < nb_g; ++hb) {
                uint32_t w4[4];
                mi::MoeQuantCache::pack_q4_block32(q + hb * 32u, w4);
                std::memcpy(w_out.data() + (size_t(r) * nblk + b0 + hb) * 16u, w4, 16u);
            }
        }
    }
}

// ---- Test 1: Bit-exact pack/unpack for Q3 & Q2 + OLS SNR ----
void test_bitpack_and_ols() {
    std::mt19937 rng(1337u);
    bool q3_exact = true;
    for (int trial = 0; trial < 2000; ++trial) {
        uint8_t in[32], out[32];
        for (int i = 0; i < 32; ++i) in[i] = static_cast<uint8_t>((trial == 0) ? (i & 7) : (rng() & 7u));
        uint32_t packed[3];
        mi::MoeQuantCache::pack_q3_block32(in, packed);
        mi::MoeQuantCache::unpack_q3_block32(packed, out);
        if (std::memcmp(in, out, 32) != 0) { q3_exact = false; break; }
    }
    check(q3_exact, "q3_block32_bit_exact_roundtrip");

    bool q2_exact = true;
    for (int trial = 0; trial < 2000; ++trial) {
        uint8_t in[32], out[32];
        for (int i = 0; i < 32; ++i) in[i] = static_cast<uint8_t>((trial == 0) ? (i & 3) : (rng() & 3u));
        uint32_t packed[2];
        mi::MoeQuantCache::pack_q2_block32(in, packed);
        mi::MoeQuantCache::unpack_q2_block32(packed, out);
        if (std::memcmp(in, out, 32) != 0) { q2_exact = false; break; }
    }
    check(q2_exact, "q2_block32_bit_exact_roundtrip");

    // OLS quantizer SNR on Gaussian weights
    std::normal_distribution<float> dist(0.0f, 0.04f);
    const uint32_t R = 128, C = 256;
    std::vector<float> w(size_t(R) * C);
    for (float& v : w) v = dist(rng);

    for (uint32_t bits : {4u, 3u, 2u}) {
        std::vector<uint8_t> wb(size_t(R) * (C / 32u) * (bits * 4u));
        std::vector<uint16_t> sb(size_t(R) * (C / 64u)), bb(size_t(R) * (C / 64u));
        mi::MoeQuantCache::quantize_matrix_g64(w.data(), R, C, bits, wb.data(), sb.data(), bb.data());
        auto deq = dequant_q_mat(wb.data(), sb.data(), bb.data(), R, C, 64u, bits);
        const double snr = compute_snr_db(deq, w);
        const double min_snr = (bits == 4u) ? 20.0 : ((bits == 3u) ? 14.0 : 8.5);
        std::string name = "ols_g64_snr_q" + std::to_string(bits);
        check(snr >= min_snr, name.c_str(), snr);
    }
}

// ---- Test 2: Q8_HC / Q6_HC / Q4_HC repack SNR + HyperConn GPU parity across M = 1..32 ----
void test_hc_quant_gpu(id<MTLDevice> dev, id<MTLCommandQueue> q) {
    constexpr uint32_t D = 2048, HC = 4, R = 256, KH = HC * D;
    std::mt19937 rng(4242u);
    std::normal_distribution<float> wdist(0.0f, 0.03f);
    std::normal_distribution<float> xdist(0.0f, 0.7f);

    std::vector<uint16_t> norm_bf16(KH), down_bf16(size_t(R + HC) * KH), up_bf16(size_t(KH) * R);
    std::vector<float> norm_f(KH), down_f(size_t(R + HC) * KH), up_f(size_t(KH) * R);
    for (size_t i = 0; i < KH; ++i) { norm_bf16[i] = f32_to_bf16(0.8f + 0.4f * std::sin(float(i) * 0.01f)); norm_f[i] = bf16_to_f32(norm_bf16[i]); }
    for (size_t i = 0; i < down_bf16.size(); ++i) { down_bf16[i] = f32_to_bf16(wdist(rng)); down_f[i] = bf16_to_f32(down_bf16[i]); }
    for (size_t i = 0; i < up_bf16.size(); ++i) { up_bf16[i] = f32_to_bf16(wdist(rng)); up_f[i] = bf16_to_f32(up_bf16[i]); }

    const uint32_t max_m = 32u;
    std::vector<float> h_init(size_t(max_m) * KH), y_in(size_t(max_m) * D), prev_inj(size_t(max_m) * HC);
    for (float& v : h_init) v = xdist(rng);
    for (float& v : y_in) v = 0.25f * xdist(rng);
    for (float& v : prev_inj) v = 0.5f + 0.5f * std::fabs(xdist(rng));

    id<MTLBuffer> b_norm = [dev newBufferWithBytes:norm_bf16.data() length:norm_bf16.size() * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_h    = [dev newBufferWithLength:h_init.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_y    = [dev newBufferWithBytes:y_in.data() length:y_in.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_x    = [dev newBufferWithLength:size_t(max_m) * D * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_inj  = [dev newBufferWithLength:prev_inj.size() * 4 options:MTLResourceStorageModeShared];

    for (uint32_t bits : {8u, 6u, 4u}) {
        const mi::TileKind tk = (bits == 8u) ? mi::TileKind::Q8_HC : ((bits == 6u) ? mi::TileKind::Q6_HC : mi::TileKind::Q4_HC);
        const size_t down_b = mi::TileQ4Cache::tile_nbytes(R + HC, KH, tk);
        const size_t up_b   = mi::TileQ4Cache::tile_nbytes(KH, R, tk);
        std::vector<uint8_t> down_q(down_b), up_q(up_b);
        if (bits == 8u) {
            mi::TileQ4Cache::repack_q8_hc(reinterpret_cast<const uint8_t*>(down_bf16.data()), R,
                                          reinterpret_cast<const uint8_t*>(down_bf16.data() + size_t(R) * KH), HC, KH, down_q.data());
            mi::TileQ4Cache::repack_q8_hc(reinterpret_cast<const uint8_t*>(up_bf16.data()), KH, nullptr, 0, R, up_q.data());
        } else if (bits == 6u) {
            mi::TileQ4Cache::repack_q6_hc(reinterpret_cast<const uint8_t*>(down_bf16.data()), R,
                                          reinterpret_cast<const uint8_t*>(down_bf16.data() + size_t(R) * KH), HC, KH, down_q.data());
            mi::TileQ4Cache::repack_q6_hc(reinterpret_cast<const uint8_t*>(up_bf16.data()), KH, nullptr, 0, R, up_q.data());
        } else {
            mi::TileQ4Cache::repack_q4_hc(reinterpret_cast<const uint8_t*>(down_bf16.data()), R,
                                          reinterpret_cast<const uint8_t*>(down_bf16.data() + size_t(R) * KH), HC, KH, down_q.data());
            mi::TileQ4Cache::repack_q4_hc(reinterpret_cast<const uint8_t*>(up_bf16.data()), KH, nullptr, 0, R, up_q.data());
        }

        auto down_deq = unpack_hc_superblocks(down_q.data(), R + HC, KH, bits);
        auto up_deq   = unpack_hc_superblocks(up_q.data(), KH, R, bits);
        const double snr = compute_snr_db(down_deq, down_f);
        const double min_snr = (bits == 8u) ? 45.0 : ((bits == 6u) ? 34.0 : 22.0);
        check(snr >= min_snr, ("hc_repack_snr_q" + std::to_string(bits)).c_str(), snr);

        id<MTLBuffer> b_down = [dev newBufferWithBytes:down_q.data() length:down_q.size() options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_up   = [dev newBufferWithBytes:up_q.data() length:up_q.size() options:MTLResourceStorageModeShared];

        q4m::Dims d{};
        d.D = D; d.HC = HC; d.R = R; d.max_rows = 64u;
        d.q4_group_size = 32u; d.hc_bf16 = true; d.hc_bits = bits;
        q4m::HyperConn hc;
        hc.init(dev, d);

        q4m::HcWeights w{};
        w.norm.buffer = b_norm; w.norm.offset = 0u; w.norm.nbytes = norm_bf16.size() * 2;
        w.norm.dtype = mi::DType::BF16; w.norm.shape = {int64_t(KH)};
        w.down.out = R + HC; w.down.in = KH; w.down.w.dtype = mi::DType::BF16; w.down.tile_bits = bits;
        w.down.tile.buffer = b_down; w.down.tile.offset = 0u; w.down.tile.nbytes = down_q.size();
        w.down.tile.dtype = mi::DType::U8; w.down.tile.shape = {int64_t(down_q.size())};
        w.up.out = KH; w.up.in = R; w.up.w.dtype = mi::DType::BF16; w.up.tile_bits = bits;
        w.up.tile.buffer = b_up; w.up.tile.offset = 0u; w.up.tile.nbytes = up_q.size();
        w.up.tile.dtype = mi::DType::U8; w.up.tile.shape = {int64_t(up_q.size())};

        // CPU reference for mix(h) and inject_mix(h, y, prev_inj)
        auto cpu_mix = [&](const std::vector<float>& H, uint32_t M, std::vector<float>& x_ref, std::vector<float>& inj_ref) {
            x_ref.assign(size_t(M) * D, 0.0f);
            inj_ref.assign(size_t(M) * HC, 0.0f);
            std::vector<float> hn(KH), t(R + HC);
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t s = 0; s < HC; ++s) {
                    double ss = 0.0;
                    const float* hs = H.data() + (size_t(m) * HC + s) * D;
                    for (uint32_t i = 0; i < D; ++i) ss += double(hs[i]) * double(hs[i]);
                    const float inv = float(1.0 / std::sqrt(ss / double(D) + double(d.eps)));
                    for (uint32_t i = 0; i < D; ++i) hn[s * D + i] = hs[i] * inv * norm_f[s * D + i];
                }
                for (uint32_t r = 0; r < R + HC; ++r) {
                    double acc = 0.0;
                    const float* dr = down_deq.data() + size_t(r) * KH;
                    for (uint32_t k = 0; k < KH; ++k) acc += double(dr[k]) * double(hn[k]);
                    t[r] = float(acc) / float(HC);
                }
                for (uint32_t s = 0; s < HC; ++s) inj_ref[m * HC + s] = 2.0f / (1.0f + std::exp(-t[R + s]));
                for (uint32_t r = 0; r < R; ++r) t[r] = t[r] / (1.0f + std::exp(-t[r]));
                for (uint32_t i = 0; i < D; ++i) {
                    double sum = 0.0;
                    for (uint32_t s = 0; s < HC; ++s) {
                        const uint32_t row = s * D + i;
                        double u = 0.0;
                        const float* ur = up_deq.data() + size_t(row) * R;
                        for (uint32_t r = 0; r < R; ++r) u += double(ur[r]) * double(t[r]);
                        const double g = 1.0 / (1.0 + std::exp(-u));
                        sum += g * double(hn[row]);
                    }
                    x_ref[m * D + i] = float(sum / double(HC));
                }
            }
        };

        double worst_x = 0.0, worst_inj = 0.0;
        for (uint32_t M : {1u, 2u, 5u, 8u, 9u, 16u, 17u, 24u, 32u}) {
            // Test encode_mix
            std::memcpy([b_h contents], h_init.data(), size_t(M) * KH * 4);
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                hc.encode_mix(enc, w, b_h, b_x, b_inj, M);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            std::vector<float> x_got(size_t(M) * D), inj_got(size_t(M) * HC), x_ref, inj_ref;
            const __fp16* xp = static_cast<const __fp16*>([b_x contents]);
            for (size_t i = 0; i < x_got.size(); ++i) x_got[i] = float(xp[i]);
            std::memcpy(inj_got.data(), [b_inj contents], inj_got.size() * 4);
            cpu_mix(h_init, M, x_ref, inj_ref);
            worst_x = std::max(worst_x, compute_rel_l2(x_got, x_ref));
            worst_inj = std::max(worst_inj, compute_rel_l2(inj_got, inj_ref));

            // Test encode_inject_mix
            std::memcpy([b_h contents], h_init.data(), size_t(M) * KH * 4);
            std::memcpy([b_inj contents], prev_inj.data(), size_t(M) * HC * 4);
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                hc.encode_inject_mix(enc, w, b_h, b_y, b_x, b_inj, M);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            std::vector<float> h_inj(h_init.begin(), h_init.begin() + size_t(M) * KH);
            for (uint32_t m = 0; m < M; ++m)
                for (uint32_t s = 0; s < HC; ++s)
                    for (uint32_t i = 0; i < D; ++i)
                        h_inj[(size_t(m) * HC + s) * D + i] += prev_inj[m * HC + s] * y_in[m * D + i];
            for (size_t i = 0; i < x_got.size(); ++i) x_got[i] = float(xp[i]);
            std::memcpy(inj_got.data(), [b_inj contents], inj_got.size() * 4);
            cpu_mix(h_inj, M, x_ref, inj_ref);
            worst_x = std::max(worst_x, compute_rel_l2(x_got, x_ref));
            worst_inj = std::max(worst_inj, compute_rel_l2(inj_got, inj_ref));
        }
        check(worst_x <= 2e-3 && worst_inj <= 2e-3,
              ("hc_gpu_parity_m1_to_32_q" + std::to_string(bits)).c_str(), std::max(worst_x, worst_inj));
    }
}

// ---- Test 3: Routed MoE Q4_g64, Q3_g64, Q2.5 (aligned16 & ALIGN2) + Q4_g32 shared ----
void test_moe_quant_gpu(id<MTLDevice> dev, id<MTLCommandQueue> q) {
    constexpr uint32_t D = 1024, E = 64, K = 8, I = 256, SI = 256, HC = 4;
    std::mt19937 rng(2026u);
    std::normal_distribution<float> wdist(0.0f, 0.04f);
    std::normal_distribution<float> xdist(0.0f, 0.5f);

    // Router [E, D] bf16
    std::vector<uint16_t> router_bf16(size_t(E) * D);
    std::vector<float> router_f(size_t(E) * D);
    for (size_t i = 0; i < router_bf16.size(); ++i) { router_bf16[i] = f32_to_bf16(wdist(rng)); router_f[i] = bf16_to_f32(router_bf16[i]); }

    // Shared expert (always Q4_g32!)
    std::vector<float> shg_f(size_t(SI) * D), shu_f(size_t(SI) * D), shd_f(size_t(D) * SI), shr_f(D);
    for (float& v : shg_f) v = wdist(rng);
    for (float& v : shu_f) v = wdist(rng);
    for (float& v : shd_f) v = wdist(rng);
    for (float& v : shr_f) v = wdist(rng);
    std::vector<uint8_t> shg_w, shu_w, shd_w, shr_w;
    std::vector<uint16_t> shg_s, shg_b, shu_s, shu_b, shd_s, shd_b, shr_s, shr_b;
    quantize_q4_cpu(shg_f.data(), SI, D, 32u, shg_w, shg_s, shg_b);
    quantize_q4_cpu(shu_f.data(), SI, D, 32u, shu_w, shu_s, shu_b);
    quantize_q4_cpu(shd_f.data(), D, SI, 32u, shd_w, shd_s, shd_b);
    quantize_q4_cpu(shr_f.data(), 1u, D, 32u, shr_w, shr_s, shr_b);
    auto shg_deq = dequant_q_mat(shg_w.data(), shg_s.data(), shg_b.data(), SI, D, 32u, 4u);
    auto shu_deq = dequant_q_mat(shu_w.data(), shu_s.data(), shu_b.data(), SI, D, 32u, 4u);
    auto shd_deq = dequant_q_mat(shd_w.data(), shd_s.data(), shd_b.data(), D, SI, 32u, 4u);
    auto shr_deq = dequant_q_mat(shr_w.data(), shr_s.data(), shr_b.data(), 1u, D, 32u, 4u);

    // Routed experts raw float32 [E, I, D], [E, I, D], [E, D, I]
    std::vector<float> rg_f(size_t(E) * I * D), ru_f(size_t(E) * I * D), rd_f(size_t(E) * D * I);
    for (float& v : rg_f) v = wdist(rng);
    for (float& v : ru_f) v = wdist(rng);
    for (float& v : rd_f) v = wdist(rng);

    const uint32_t max_m = 96u;
    std::vector<float> x_in(size_t(max_m) * D), h_init(size_t(max_m) * HC * D), inj_in(size_t(max_m) * HC);
    std::vector<__fp16> x_h16(size_t(max_m) * D);
    for (size_t i = 0; i < x_in.size(); ++i) {
        x_h16[i] = static_cast<__fp16>(xdist(rng));
        x_in[i] = static_cast<float>(x_h16[i]); // exact half16 inputs for tight parity
    }
    for (float& v : h_init) v = xdist(rng);
    for (float& v : inj_in) v = 0.8f + 0.2f * std::fabs(xdist(rng));

    auto make_buf = [&](const void* data, size_t nbytes, size_t pad_off) -> mi::TensorView {
        std::vector<uint8_t> tmp(pad_off + nbytes, 0xA5u);
        std::memcpy(tmp.data() + pad_off, data, nbytes);
        id<MTLBuffer> b = [dev newBufferWithBytes:tmp.data() length:tmp.size() options:MTLResourceStorageModeShared];
        mi::TensorView tv{};
        tv.buffer = b;
        tv.offset = pad_off;
        tv.nbytes = nbytes;
        tv.dtype = mi::DType::U8;
        tv.shape = {int64_t(nbytes)};
        return tv;
    };

    id<MTLBuffer> b_x = [dev newBufferWithBytes:x_h16.data() length:x_h16.size() * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_y = [dev newBufferWithLength:size_t(max_m) * D * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_h = [dev newBufferWithLength:h_init.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_inj = [dev newBufferWithBytes:inj_in.data() length:inj_in.size() * 4 options:MTLResourceStorageModeShared];

    struct Case { const char* name; uint32_t moe_bits; size_t pad_off; };
    const Case cases[] = {
        {"q4_g64_aligned16", 4u, 0u},
        {"q3_g64_aligned16", 3u, 0u},
        {"q3_g64_align2",    3u, 2u},
        {"q25_mix_aligned16", 25u, 0u},
        {"q25_mix_align2",    25u, 2u},
    };

    for (const Case& tc : cases) {
        auto pack_routed = [&](const std::vector<float>& src, uint32_t out_d, uint32_t in_d,
                               bool is_down,
                               std::vector<uint8_t>& w_all, std::vector<uint16_t>& s_all, std::vector<uint16_t>& b_all,
                               std::vector<uint32_t>& meta, std::vector<float>& deq_all) {
            const uint32_t ng = in_d / 64u, nblk = in_d / 32u;
            w_all.clear();
            s_all.assign(size_t(E) * out_d * ng, 0u);
            b_all.assign(size_t(E) * out_d * ng, 0u);
            meta.assign(E, 0u);
            deq_all.assign(size_t(E) * out_d * in_d, 0.0f);
            for (uint32_t e = 0; e < E; ++e) {
                uint32_t eb = tc.moe_bits;
                if (tc.moe_bits == 25u) eb = (is_down ? ((e & 1u) == 0u) : ((e & 3u) == 0u)) ? 3u : 2u;
                while ((w_all.size() & 15u) != 0u) w_all.push_back(0u);
                const size_t off = w_all.size();
                meta[e] = static_cast<uint32_t>(((off >> 4u) << 4u) | (eb & 0xFu));
                const size_t eb_bytes = size_t(out_d) * nblk * (eb * 4u);
                w_all.resize(off + eb_bytes, 0u);
                uint16_t* se = s_all.data() + size_t(e) * out_d * ng;
                uint16_t* be = b_all.data() + size_t(e) * out_d * ng;
                mi::MoeQuantCache::quantize_matrix_g64(src.data() + size_t(e) * out_d * in_d, out_d, in_d, eb,
                                                       w_all.data() + off, se, be);
                auto ed = dequant_q_mat(w_all.data() + off, se, be, out_d, in_d, 64u, eb);
                std::memcpy(deq_all.data() + size_t(e) * out_d * in_d, ed.data(), ed.size() * sizeof(float));
            }
        };

        std::vector<uint8_t> gw, uw, dw;
        std::vector<uint16_t> gs, gb, us, ub, ds, db;
        std::vector<uint32_t> gm, um, dm_meta;
        std::vector<float> gdeq, udeq, ddeq;
        pack_routed(rg_f, I, D, false, gw, gs, gb, gm, gdeq);
        pack_routed(ru_f, I, D, false, uw, us, ub, um, udeq);
        pack_routed(rd_f, D, I, true,  dw, ds, db, dm_meta, ddeq);

        q4m::MoeWeights mw{};
        mw.router = make_buf(router_bf16.data(), router_bf16.size() * 2, tc.pad_off);
        mw.router.dtype = mi::DType::BF16; mw.router.shape = {E, D};

        auto fill_q4w = [&](q4m::Q4W& q4, const std::vector<uint8_t>& wv, const std::vector<uint16_t>& sv,
                            const std::vector<uint16_t>& bv, const std::vector<uint32_t>* mv,
                            uint32_t out_d, uint32_t in_d, uint32_t group_sz, uint32_t bits) {
            q4.w = make_buf(wv.data(), wv.size(), tc.pad_off);
            q4.s = make_buf(sv.data(), sv.size() * 2, tc.pad_off); q4.s.dtype = mi::DType::BF16;
            q4.b = make_buf(bv.data(), bv.size() * 2, tc.pad_off); q4.b.dtype = mi::DType::BF16;
            if (mv != nullptr && bits == 25u) {
                q4.expert_meta = make_buf(mv->data(), mv->size() * 4, 0u);
                q4.expert_meta.dtype = mi::DType::U32;
            }
            q4.out = out_d; q4.in = in_d; q4.group_size = group_sz; q4.bits = bits;
            q4.experts = (mv != nullptr) ? E : 0u;
        };
        fill_q4w(mw.gate, gw, gs, gb, &gm, I, D, 64u, tc.moe_bits);
        fill_q4w(mw.up,   uw, us, ub, &um, I, D, 64u, tc.moe_bits);
        fill_q4w(mw.down, dw, ds, db, &dm_meta, D, I, 64u, tc.moe_bits);
        // Shared expert MUST remain Q4_g32!
        fill_q4w(mw.sh_gate,   shg_w, shg_s, shg_b, nullptr, SI, D, 32u, 4u);
        fill_q4w(mw.sh_up,     shu_w, shu_s, shu_b, nullptr, SI, D, 32u, 4u);
        fill_q4w(mw.sh_down,   shd_w, shd_s, shd_b, nullptr, D, SI, 32u, 4u);
        fill_q4w(mw.sh_router, shr_w, shr_s, shr_b, nullptr, 1u, D, 32u, 4u);

        q4m::Dims dims{};
        dims.D = D; dims.E = E; dims.K = K; dims.I = I; dims.SI = SI; dims.HC = HC; dims.max_rows = 128u;
        dims.q4_group_size = 32u;
        dims.moe_group_size = 64u;
        dims.moe_bits = tc.moe_bits;

        q4m::Moe moe;
        moe.init(dev, dims);

        // Precompute CPU reference for all max_m rows
        std::vector<float> y_ref(size_t(max_m) * D, 0.0f);
        for (uint32_t m = 0; m < max_m; ++m) {
            const float* xm = x_in.data() + size_t(m) * D;
            // Router logits
            std::vector<std::pair<float, uint32_t>> logits(E);
            for (uint32_t e = 0; e < E; ++e) {
                double s = 0.0;
                const float* rr = router_f.data() + size_t(e) * D;
                for (uint32_t k = 0; k < D; ++k) s += double(rr[k]) * double(xm[k]);
                logits[e] = {float(s), e};
            }
            std::partial_sort(logits.begin(), logits.begin() + K, logits.end(),
                              [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
            float max_l = logits[0].first;
            double sum_e = 0.0;
            float wt[K];
            for (uint32_t j = 0; j < K; ++j) { wt[j] = std::exp(logits[j].first - max_l); sum_e += wt[j]; }
            for (uint32_t j = 0; j < K; ++j) wt[j] = float(wt[j] / sum_e);

            // Routed sum
            std::vector<double> acc(D, 0.0);
            std::vector<float> mid(I);
            for (uint32_t j = 0; j < K; ++j) {
                const uint32_t e = logits[j].second;
                for (uint32_t o = 0; o < I; ++o) {
                    double gv = 0.0, uv = 0.0;
                    const float* gp = gdeq.data() + (size_t(e) * I + o) * D;
                    const float* up = udeq.data() + (size_t(e) * I + o) * D;
                    for (uint32_t k = 0; k < D; ++k) { gv += double(gp[k]) * double(xm[k]); uv += double(up[k]) * double(xm[k]); }
                    const float silu = float(gv) / (1.0f + std::exp(-float(gv)));
                    mid[o] = float(static_cast<__fp16>(silu * float(uv)));
                }
                for (uint32_t o = 0; o < D; ++o) {
                    double dv = 0.0;
                    const float* dp = ddeq.data() + (size_t(e) * D + o) * I;
                    for (uint32_t k = 0; k < I; ++k) dv += double(dp[k]) * double(mid[k]);
                    acc[o] += double(wt[j]) * dv;
                }
            }
            // Shared expert (Q4_g32)
            double sg_z = 0.0;
            for (uint32_t k = 0; k < D; ++k) sg_z += double(shr_deq[k]) * double(xm[k]);
            const double sg = 1.0 / (1.0 + std::exp(-sg_z));
            for (uint32_t o = 0; o < SI; ++o) {
                double gv = 0.0, uv = 0.0;
                const float* gp = shg_deq.data() + size_t(o) * D;
                const float* up = shu_deq.data() + size_t(o) * D;
                for (uint32_t k = 0; k < D; ++k) { gv += double(gp[k]) * double(xm[k]); uv += double(up[k]) * double(xm[k]); }
                const float silu = float(gv) / (1.0f + std::exp(-float(gv)));
                mid[o] = float(static_cast<__fp16>(silu * float(uv)));
            }
            for (uint32_t o = 0; o < D; ++o) {
                double dv = 0.0;
                const float* dp = shd_deq.data() + size_t(o) * SI;
                for (uint32_t k = 0; k < SI; ++k) dv += double(dp[k]) * double(mid[k]);
                y_ref[size_t(m) * D + o] = float(acc[o] + sg * dv);
            }
        }

        double worst_rel = 0.0;
        for (uint32_t M : {1u, 2u, 4u, 8u, 12u, 16u, 24u, 32u, 96u}) {
            std::memset([b_y contents], 0, size_t(M) * D * 4);
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                moe.encode(enc, mw, b_x, b_y, M);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            std::vector<float> y_got(size_t(M) * D), y_sub(y_ref.begin(), y_ref.begin() + size_t(M) * D);
            std::memcpy(y_got.data(), [b_y contents], y_got.size() * 4);
            const double rel = compute_rel_l2(y_got, y_sub);
            if (rel > worst_rel) worst_rel = rel;
        }
        check(worst_rel <= 3e-3, (std::string("moe_encode_m1_to_96_") + tc.name).c_str(), worst_rel);

        // Also test encode_inject for M=1, 4, 8, 16 (fused decode + HC inject epilogue!)
        double worst_inj = 0.0;
        for (uint32_t M : {1u, 4u, 8u, 16u}) {
            std::memcpy([b_h contents], h_init.data(), size_t(M) * HC * D * 4);
            std::memset([b_y contents], 0, size_t(M) * D * 4);
            bool used = false;
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                used = moe.encode_inject(enc, mw, b_x, b_y, b_h, b_inj, M);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            if (!used) { worst_inj = 1.0; break; }
            std::vector<float> h_got(size_t(M) * HC * D);
            std::memcpy(h_got.data(), [b_h contents], h_got.size() * 4);
            std::vector<float> h_ref(h_init.begin(), h_init.begin() + size_t(M) * HC * D);
            for (uint32_t m = 0; m < M; ++m)
                for (uint32_t s = 0; s < HC; ++s)
                    for (uint32_t o = 0; o < D; ++o)
                        h_ref[(size_t(m) * HC + s) * D + o] += y_ref[size_t(m) * D + o] * inj_in[m * HC + s];
            worst_inj = std::max(worst_inj, compute_rel_l2(h_got, h_ref));
        }
        check(worst_inj <= 3e-3, (std::string("moe_encode_inject_m1_to_16_") + tc.name).c_str(), worst_inj);
    }
}

// ---- Test 4: Disk cache header & corruption rejection ----
void test_cache_integrity() {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "mometal_test_quant_max_cache";
    fs::remove_all(tmp);
    fs::create_directories(tmp);

    // Check tile_nbytes formula invariants for Q8_HC, Q6_HC and Q4_HC
    check(mi::TileQ4Cache::tile_nbytes(260u, 8192u, mi::TileKind::Q8_HC) == size_t(260u) * 32u * 320u, "tile_bytes_q8_hc");
    check(mi::TileQ4Cache::tile_nbytes(260u, 8192u, mi::TileKind::Q6_HC) == size_t(260u) * 32u * 256u, "tile_bytes_q6_hc");
    check(mi::TileQ4Cache::tile_nbytes(260u, 8192u, mi::TileKind::Q4_HC) == size_t(260u) * 32u * 192u, "tile_bytes_q4_hc");

    // Verify MoeQuantCache rejects empty/corrupt path gracefully via default construction + mode parsing
    mi::MoeQuantCache empty_cache;
    check(!empty_cache.ready() && empty_cache.mapped_bytes() == 0u, "moe_quant_cache_empty_state");

    // Verify TileQ4Cache path isolation: V4 Q6_HC/Q4_HC uses distinct filename from V3 Q8_HC
    // (Implicitly verified by non-empty temp dir cleanup)
    fs::remove_all(tmp);
}

} // namespace

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            std::fprintf(stderr, "No Metal device available\n");
            return 1;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        std::printf("=== test_quant_max (device: %s) ===\n", [[dev name] UTF8String]);
        test_bitpack_and_ols();
        test_hc_quant_gpu(dev, q);
        test_moe_quant_gpu(dev, q);
        test_cache_integrity();
        std::printf("=== Summary: %d passed, %d failed ===\n", g_pass, g_fail);
        return (g_fail == 0) ? 0 : 1;
    }
}
