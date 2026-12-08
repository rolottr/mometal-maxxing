// Offline TFC shader suite verification:
//  1. Pure-C++20 shape predicates & FC argument builders (mi::linear_roles.hpp).
//  2. Load EVERY embedded precompiled .metallib archive with zero runtime Metal source compilation.
//  3. Specialize all 12 SwiGLU roles, all 22 Linear roles, fused MLP reducers/norms, and utilities from tfc_linear_m30.metallib.
//  4. Verify AGX SRAM / threadgroup occupancy gates (e.g. tfc_q4d_gdn_core_m1 <= 2560 B vs m8).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "linear_roles.hpp"
#include "metal_ctx.hpp"
#include "mometal_fc.h"
#include "tile_cache.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_fails = 0;

#define EXPECT(cond, msg, ...)                                                          \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            std::fprintf(stderr, "FAIL %s:%d: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            ++g_fails;                                                                  \
        }                                                                               \
    } while (0)

}  // namespace

int main() {
    @autoreleasepool {
        // 1. Pure shape constraint predicates.
        std::string why;
        EXPECT(mi::mlp_fused_supported(5120u, 17408u, &why), "27B MLP shape should be supported");
        EXPECT(!mi::mlp_fused_supported(256u, 1024u, &why) && !why.empty(), "small MLP shape should be rejected");
        EXPECT(!mi::mlp_fused_supported(5120u, 3072u, &why), "I < 6144 should be rejected");
        EXPECT(mi::swiglu_supported(17408u, 5120u), "27B SwiGLU shape should be supported");
        EXPECT(!mi::swiglu_supported(100u, 5120u, &why) && !why.empty(), "N %% 32 != 0 should be rejected");
        EXPECT(mi::linear_supported(5120u, 17408u), "27B linear shape should be supported");
        EXPECT(!mi::linear_supported(32u, 5120u, &why) && !why.empty(), "N %% 64 != 0 should be rejected");
        EXPECT(mi::linear_sk(6144u) == 2u && mi::linear_sk(12288u) == 4u, "linear_sk split threshold");

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        EXPECT(dev != nil, "Metal device required");
        if (dev == nil) return 2;

        // 2. Load every offline precompiled embedded .metallib.
        const char* kMetallibs[] = {
            "common_m30.metallib",
            "ane_mlp_m30.metallib",
            "unified_attn_m30.metallib",
            "qwen38_m30.metallib",
            "dflash_m30.metallib",
            "inkling2_m30.metallib",
            "vision_m30.metallib",
            "tfc_ops_m30.metallib",
            "tfc_head_m30.metallib",
            "tfc_loop_m30.metallib",
            "tfc_qsa_m30.metallib",
            "tfc_hc_ple_m30.metallib",
            "tfc_moe_m30.metallib",
            "tfc_gdn_m30.metallib",
            "tfc_q4dec_m30.metallib",
            "tfc_linear_m30.metallib",
        };
        id<MTLLibrary> lin_lib = nil;
        id<MTLLibrary> q4dec_lib = nil;
        id<MTLLibrary> uattn_lib = nil;
        for (const char* name : kMetallibs) {
            id<MTLLibrary> lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, name);
            EXPECT(lib != nil, "failed to load embedded metallib %s", name);
            if (std::string(name) == "tfc_linear_m30.metallib") lin_lib = lib;
            if (std::string(name) == "tfc_q4dec_m30.metallib") q4dec_lib = lib;
            if (std::string(name) == "unified_attn_m30.metallib") uattn_lib = lib;
        }

        // 3. Specialize every SwiGLU role, every Linear role, fused MLP helpers, and utilities.
        if (lin_lib != nil) {
            constexpr uint32_t H = 5120u, I = 17408u;
            for (int r = 0; r < mi::SW_COUNT; ++r) {
                const mi::TfcLinearArgs a = mi::swiglu_tfc_args(r, I, H);
                id<MTLComputePipelineState> pso = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                    dev, "test_tfc", lin_lib, a.fn, a.u32, a.b);
                EXPECT(pso != nil, "failed SwiGLU PSO role=%d (%s)", r, a.fn);
            }
            for (bool a16 : {true, false}) {
                for (int r = 0; r < mi::LIN_COUNT; ++r) {
                    const mi::TfcLinearArgs a = mi::linear_tfc_args(r, H, I, a16);
                    id<MTLComputePipelineState> pso = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                        dev, "test_tfc", lin_lib, a.fn, a.u32, a.b);
                    EXPECT(pso != nil, "failed Linear PSO role=%d a16=%d (%s)", r, a16 ? 1 : 0, a.fn);
                }
            }
            auto check_fc = [&](const char* fn, const std::vector<std::pair<uint32_t, uint32_t>>& u32s) {
                id<MTLComputePipelineState> pso = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                    dev, "test_tfc", lin_lib, fn, u32s, {});
                EXPECT(pso != nil, "failed PSO %s", fn);
                return pso;
            };
            check_fc("tfc_lin_gemv1_argmax", {{mi::fc::FC_DIM_N, 248320u}, {mi::fc::FC_DIM_K, H}});
            check_fc("tfc_lin_reduce_add_sumsq", {{mi::fc::FC_DIM_N, H}, {mi::fc::FC_SPLIT_K, 4u}});
            id<MTLComputePipelineState> r1 = check_fc("tfc_lin_reduce1_norm", {{mi::fc::FC_DIM_N, H}, {mi::fc::FC_SPLIT_K, 2u}});
            EXPECT(r1 != nil && [r1 maxTotalThreadsPerThreadgroup] >= 1024u, "reduce1_norm requires >= 1024 TG threads");
            for (const char* fn : {"tfc_lin_rms_apply", "tfc_copy_f32", "tfc_proj_edit"}) {
                id<MTLComputePipelineState> pso = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_cached(
                    dev, "test_tfc", lin_lib, fn);
                EXPECT(pso != nil, "failed utility PSO %s", fn);
            }
        }

        // 4. Verify tfc_q4d_gdn_core_m1 keeps minimal TG SRAM (< 2.5 KiB) while m8 stays <= 20 KiB.
        if (q4dec_lib != nil) {
            const std::vector<std::pair<uint32_t, uint32_t>> gdn_u32 = {
                {mi::fc::FC_GDN_HK, 16u}, {mi::fc::FC_GDN_HV, 32u}, {mi::fc::FC_HEAD_DIM, 128u}
            };
            const std::vector<std::pair<uint32_t, bool>> gdn_b = {{mi::fc::FC_GATE_SIGMOID, false}};
            id<MTLComputePipelineState> m1 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                dev, "test_tfc", q4dec_lib, "tfc_q4d_gdn_core_m1", gdn_u32, gdn_b);
            id<MTLComputePipelineState> m8 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                dev, "test_tfc", q4dec_lib, "tfc_q4d_gdn_core_m8", gdn_u32, gdn_b);
            EXPECT(m1 != nil && m8 != nil, "failed to specialize tfc_q4d_gdn_core_m1 / m8");
            if (m1 != nil && m8 != nil) {
                const NSUInteger tg1 = [m1 staticThreadgroupMemoryLength];
                const NSUInteger tg8 = [m8 staticThreadgroupMemoryLength];
                EXPECT(tg1 <= 2560u, "tfc_q4d_gdn_core_m1 static TG memory %lu > 2560 B", (unsigned long)tg1);
                EXPECT(tg8 > tg1 && tg8 <= 20480u, "tfc_q4d_gdn_core_m8 static TG memory %lu unexpected", (unsigned long)tg8);
                std::printf("test_tfc_shaders: 16 embedded metallibs + 65 TFC linear/MLP PSOs OK (gdn_core_m1=%lu B, m8=%lu B)\n",
                            (unsigned long)tg1, (unsigned long)tg8);
            }
        }

        // 5. Verify reg4d NQ8 template split keeps per-PSO threadgroup SRAM minimal.
        if (uattn_lib != nil) {
            const std::vector<std::pair<uint32_t, uint32_t>> u_u32 = {
                {20u, 256u}, {21u, 6u}, {22u, 1u}
            };
            id<MTLComputePipelineState> r1 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                dev, "test_tfc", uattn_lib, "mometal_unified_attn_p1_reg4d_nq1", u_u32, {});
            id<MTLComputePipelineState> r2 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                dev, "test_tfc", uattn_lib, "mometal_unified_attn_p1_reg4d_nq2", u_u32, {});
            id<MTLComputePipelineState> r3 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                dev, "test_tfc", uattn_lib, "mometal_unified_attn_p1_reg4d_nq3", u_u32, {});
            EXPECT(r1 != nil && r2 != nil && r3 != nil, "failed reg4d_nq{1,2,3} PSOs");
            if (r1 && r2 && r3) {
                const NSUInteger s1 = [r1 staticThreadgroupMemoryLength];
                const NSUInteger s2 = [r2 staticThreadgroupMemoryLength];
                const NSUInteger s3 = [r3 staticThreadgroupMemoryLength];
                EXPECT(s1 <= 1536u && s2 > s1 && s2 <= 2816u && s3 > s2 && s3 <= 4096u,
                       "reg4d_nq SRAM scaling violated: nq1=%lu nq2=%lu nq3=%lu",
                       (unsigned long)s1, (unsigned long)s2, (unsigned long)s3);
                std::printf("test_tfc_shaders: reg4d split SRAM OK (nq1=%lu B, nq2=%lu B, nq3=%lu B)\n",
                            (unsigned long)s1, (unsigned long)s2, (unsigned long)s3);
            }
        }

        // 6. Full GPU vs CPU numerical parity for Tile288 / Tile576 across M=1, M=5..7, M=13, M=21, M=73 and multi-row reduce1_norm.
        if (lin_lib != nil) {
            constexpr uint32_t N = 128u, K = 512u, G = K / 64u, KW = K / 8u;
            uint64_t rng = 0x123456789ABCDEF0ull;
            auto next_u32 = [&]() -> uint32_t {
                rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                return static_cast<uint32_t>(rng);
            };
            auto bf16_from_f32 = [](float v) -> uint16_t {
                uint32_t u = 0; std::memcpy(&u, &v, 4); return static_cast<uint16_t>(u >> 16);
            };
            auto f32_from_bf16 = [](uint16_t b) -> float {
                uint32_t u = static_cast<uint32_t>(b) << 16; float v = 0; std::memcpy(&v, &u, 4); return v;
            };
            auto silu_f = [](float x) -> float { return x / (1.0f + std::exp(-x)); };

            std::vector<uint32_t> w0(N * KW), w1(N * KW);
            std::vector<uint16_t> s0(N * G), b0(N * G), s1(N * G), b1(N * G);
            for (auto& x : w0) x = next_u32();
            for (auto& x : w1) x = next_u32();
            for (size_t i = 0; i < N * G; ++i) {
                s0[i] = bf16_from_f32(0.01f + 0.03f * ((next_u32() & 255u) / 255.0f));
                b0[i] = bf16_from_f32(-0.2f + 0.4f * ((next_u32() & 255u) / 255.0f));
                s1[i] = bf16_from_f32(0.01f + 0.03f * ((next_u32() & 255u) / 255.0f));
                b1[i] = bf16_from_f32(-0.2f + 0.4f * ((next_u32() & 255u) / 255.0f));
            }
            const size_t t288_sz = mi::TileQ4Cache::tile_nbytes(N, K, mi::TileKind::TILE288);
            const size_t t576_sz = mi::TileQ4Cache::tile_nbytes(N, K, mi::TileKind::TILE576);
            id<MTLBuffer> buf_t288 = [dev newBufferWithLength:t288_sz options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_t576 = [dev newBufferWithLength:t576_sz options:MTLResourceStorageModeShared];
            mi::TileQ4Cache::repack_tile288(reinterpret_cast<const uint8_t*>(w0.data()),
                                            reinterpret_cast<const uint8_t*>(s0.data()),
                                            reinterpret_cast<const uint8_t*>(b0.data()),
                                            N, K, reinterpret_cast<uint8_t*>([buf_t288 contents]));
            mi::TileQ4Cache::repack_tile576(reinterpret_cast<const uint8_t*>(w0.data()),
                                            reinterpret_cast<const uint8_t*>(s0.data()),
                                            reinterpret_cast<const uint8_t*>(b0.data()),
                                            reinterpret_cast<const uint8_t*>(w1.data()),
                                            reinterpret_cast<const uint8_t*>(s1.data()),
                                            reinterpret_cast<const uint8_t*>(b1.data()),
                                            N, K, reinterpret_cast<uint8_t*>([buf_t576 contents]));

            constexpr uint32_t MAX_M = 73u;
            id<MTLBuffer> buf_x  = [dev newBufferWithLength:MAX_M * K * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_y  = [dev newBufferWithLength:MAX_M * N * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_yh = [dev newBufferWithLength:MAX_M * N * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_p  = [dev newBufferWithLength:4u * MAX_M * N * 4u options:MTLResourceStorageModeShared];
            __fp16* xp = reinterpret_cast<__fp16*>([buf_x contents]);
            for (uint32_t i = 0; i < MAX_M * K; ++i) {
                xp[i] = static_cast<__fp16>(-0.5f + ((next_u32() & 1023u) / 1023.0f));
            }

            auto cpu_dot = [&](const std::vector<uint32_t>& w, const std::vector<uint16_t>& sc,
                               const std::vector<uint16_t>& bi, uint32_t m, uint32_t n) -> float {
                double acc = 0.0;
                for (uint32_t g = 0; g < G; ++g) {
                    const double s = f32_from_bf16(sc[n * G + g]);
                    const double b = f32_from_bf16(bi[n * G + g]);
                    for (uint32_t wi = 0; wi < 8u; ++wi) {
                        const uint32_t word = w[n * KW + g * 8u + wi];
                        for (uint32_t nib = 0; nib < 8u; ++nib) {
                            const double q = static_cast<double>((word >> (4u * nib)) & 0xFu);
                            const double xv = static_cast<double>(xp[m * K + g * 64u + wi * 8u + nib]);
                            acc += (q * s + b) * xv;
                        }
                    }
                }
                return static_cast<float>(acc);
            };

            id<MTLCommandQueue> q = [dev newCommandQueue];
            struct QmmP { uint32_t M, N, K, add_res; };
            struct QmmSkP { uint32_t M, N, K, add_res, sk; };
            const std::vector<std::pair<uint32_t, uint32_t>> nk = {{mi::fc::FC_DIM_N, N}, {mi::fc::FC_DIM_K, K}};
            auto pso_k = [&](const char* fn, const std::vector<std::pair<uint32_t, uint32_t>>& u) {
                return (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(dev, "test_tfc_tile", lin_lib, fn, u, {});
            };

            // Linear Tile288 across M in {1, 5, 13, 21, 73} (store + res)
            const uint32_t lin_ms[] = {1u, 5u, 13u, 21u, 73u};
            const char* lin_fns[]   = {"tfc_lin_t288_gemv1", "tfc_lin_t288_nb1", "tfc_lin_t288_nb2", "tfc_lin_t288_nb3", "tfc_lin_t288_tiled"};
            for (int ci = 0; ci < 5; ++ci) {
                const uint32_t M = lin_ms[ci];
                const char* fn = lin_fns[ci];
                id<MTLComputePipelineState> pso = (ci == 0) ? pso_k(fn, {{mi::fc::FC_DIM_K, K}}) : pso_k(fn, nk);
                EXPECT(pso != nil, "failed %s", fn);
                float* yp = reinterpret_cast<float*>([buf_y contents]);
                for (uint32_t i = 0; i < M * N; ++i) yp[i] = 1.25f;
                QmmP qp{M, N, K, 1u};
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:buf_t288 offset:0 atIndex:0];
                [enc setBuffer:buf_x offset:0 atIndex:1];
                [enc setBuffer:buf_y offset:0 atIndex:2];
                [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                MTLSize grid, tg = MTLSizeMake(256, 1, 1);
                if (ci == 0 || ci == 1) grid = MTLSizeMake(N / 32u, 1, 1);
                else if (ci == 2)       grid = MTLSizeMake(N / 32u, (M + 15u) / 16u, 1);
                else if (ci == 3)       grid = MTLSizeMake(N / 16u, (M + 23u) / 24u, 1);
                else                  { grid = MTLSizeMake(N / 64u, (M + 63u) / 64u, 1); tg = MTLSizeMake(128, 1, 1); }
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                float max_err = 0.0f;
                for (uint32_t m = 0; m < M; ++m)
                    for (uint32_t n = 0; n < N; ++n)
                        max_err = std::max(max_err, std::fabs(yp[m * N + n] - (1.25f + cpu_dot(w0, s0, b0, m, n))));
                EXPECT(max_err < 2e-2f, "%s (M=%u) max_err=%.5f", fn, M, max_err);
            }

            // Split-K partials + multi-row tfc_lin_reduce1_norm (M=7, SK=4)
            {
                constexpr uint32_t M = 7u, SK = 4u;
                id<MTLComputePipelineState> p_part = pso_k("tfc_lin_t288_nb1_part",
                    {{mi::fc::FC_DIM_N, N}, {mi::fc::FC_DIM_K, K}, {mi::fc::FC_SPLIT_K, SK}});
                id<MTLComputePipelineState> p_red = pso_k("tfc_lin_reduce1_norm",
                    {{mi::fc::FC_DIM_N, N}, {mi::fc::FC_SPLIT_K, SK}});
                id<MTLBuffer> buf_nw = [dev newBufferWithLength:N * 2u options:MTLResourceStorageModeShared];
                uint16_t* nwp = reinterpret_cast<uint16_t*>([buf_nw contents]);
                for (uint32_t i = 0; i < N; ++i) nwp[i] = bf16_from_f32(1.0f);
                float* yp = reinterpret_cast<float*>([buf_y contents]);
                for (uint32_t i = 0; i < M * N; ++i) yp[i] = 0.5f;
                QmmSkP sp{M, N, K, 1u, SK};
                struct NormRt { uint32_t N; float eps; } nr{N, 1e-6f};
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_part];
                [enc setBuffer:buf_t288 offset:0 atIndex:0];
                [enc setBuffer:buf_x offset:0 atIndex:1];
                [enc setBuffer:buf_p offset:0 atIndex:2];
                [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(N / 32u, 1, SK) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setComputePipelineState:p_red];
                [enc setBuffer:buf_p offset:0 atIndex:0];
                [enc setBuffer:buf_y offset:0 atIndex:1];
                [enc setBuffer:buf_nw offset:0 atIndex:2];
                [enc setBuffer:buf_yh offset:0 atIndex:3];
                [enc setBytes:&nr length:sizeof(nr) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                __fp16* yhp = reinterpret_cast<__fp16*>([buf_yh contents]);
                float max_h_err = 0.0f, max_n_err = 0.0f;
                for (uint32_t m = 0; m < M; ++m) {
                    double sq = 0.0;
                    std::vector<float> ref_h(N);
                    for (uint32_t n = 0; n < N; ++n) {
                        ref_h[n] = 0.5f + cpu_dot(w0, s0, b0, m, n);
                        max_h_err = std::max(max_h_err, std::fabs(yp[m * N + n] - ref_h[n]));
                        sq += double(ref_h[n]) * double(ref_h[n]);
                    }
                    float inv = 1.0f / std::sqrt(float(sq / N) + 1e-6f);
                    for (uint32_t n = 0; n < N; ++n) {
                        max_n_err = std::max(max_n_err, std::fabs(float(yhp[m * N + n]) - ref_h[n] * inv));
                    }
                }
                EXPECT(max_h_err < 1e-2f && max_n_err < 1e-2f, "t288_nb1_part+reduce1_norm err h=%.5f norm=%.5f", max_h_err, max_n_err);
            }

            // SwiGLU Tile576 across M in {1, 7, 13, 21, 73}
            const uint32_t sw_ms[] = {1u, 7u, 13u, 21u, 73u};
            const char* sw_fns[]   = {"tfc_sw_t576_gemv1", "tfc_sw_t576_nb1", "tfc_sw_t576_nb2", "tfc_sw_t576_nb3", "tfc_sw_t576_tiled"};
            for (int ci = 0; ci < 5; ++ci) {
                const uint32_t M = sw_ms[ci];
                const char* fn = sw_fns[ci];
                id<MTLComputePipelineState> pso = (ci == 0) ? pso_k(fn, {{mi::fc::FC_DIM_K, K}}) : pso_k(fn, nk);
                EXPECT(pso != nil, "failed %s", fn);
                QmmP qp{M, N, K, 0u};
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:buf_t576 offset:0 atIndex:0];
                [enc setBuffer:buf_x offset:0 atIndex:1];
                [enc setBuffer:buf_yh offset:0 atIndex:2];
                if (ci > 0) [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                MTLSize grid, tg = MTLSizeMake(256, 1, 1);
                if (ci == 0 || ci == 1) grid = MTLSizeMake(N / 32u, 1, 1);
                else if (ci == 2)       grid = MTLSizeMake(N / 16u, (M + 15u) / 16u, 1);
                else if (ci == 3)       grid = MTLSizeMake(N / 8u,  (M + 23u) / 24u, 1);
                else                  { grid = MTLSizeMake(N / 32u, (M + 63u) / 64u, 1); tg = MTLSizeMake(128, 1, 1); }
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                __fp16* yhp = reinterpret_cast<__fp16*>([buf_yh contents]);
                float max_err = 0.0f;
                for (uint32_t m = 0; m < M; ++m)
                    for (uint32_t n = 0; n < N; ++n) {
                        const float ref = silu_f(cpu_dot(w0, s0, b0, m, n)) * cpu_dot(w1, s1, b1, m, n);
                        max_err = std::max(max_err, std::fabs(float(yhp[m * N + n]) - ref));
                    }
                EXPECT(max_err < 3e-2f, "%s (M=%u) max_err=%.5f", fn, M, max_err);
            }
            std::printf("test_tfc_shaders: Tile288/Tile576 GPU vs CPU parity (M=1,5,7,13,21,73 + split-K reduce1_norm) OK\n");
        }

        return (g_fails == 0) ? 0 : 1;
    }
}
