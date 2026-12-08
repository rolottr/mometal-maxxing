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
        id<MTLLibrary> head_lib = nil;
        id<MTLLibrary> hc_lib = nil;
        id<MTLLibrary> uattn_lib = nil;
        for (const char* name : kMetallibs) {
            id<MTLLibrary> lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, name);
            EXPECT(lib != nil, "failed to load embedded metallib %s", name);
            if (std::string(name) == "tfc_linear_m30.metallib") lin_lib = lib;
            if (std::string(name) == "tfc_q4dec_m30.metallib") q4dec_lib = lib;
            if (std::string(name) == "tfc_head_m30.metallib") head_lib = lib;
            if (std::string(name) == "tfc_hc_ple_m30.metallib") hc_lib = lib;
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

        // 7. Qwen4 Tile288 dense verify kernels GPU vs CPU FP64 parity (seg4, out_inj, head_max, hc_down+hc_up).
        if (q4dec_lib != nil && head_lib != nil && hc_lib != nil) {
            uint64_t st = 0xCAFEBABE12345678ull;
            auto next_u32 = [&]() -> uint32_t {
                st = st * 6364136223846793005ull + 1442695040888963407ull;
                return static_cast<uint32_t>(st >> 32u);
            };
            auto bf16_from_f32 = [](float v) -> uint16_t {
                uint32_t u = 0; std::memcpy(&u, &v, 4);
                return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
            };
            auto f32_from_bf16 = [](uint16_t b) -> float {
                uint32_t u = static_cast<uint32_t>(b) << 16u;
                float f = 0.0f; std::memcpy(&f, &u, 4);
                return f;
            };
            auto silu_d = [](double x) -> double { return x / (1.0 + std::exp(-x)); };
            auto sig_d  = [](double x) -> double { return 1.0 / (1.0 + std::exp(-x)); };
            struct Q4Mat {
                uint32_t N, K;
                std::vector<uint32_t> w;
                std::vector<uint16_t> s, b;
                id<MTLBuffer> tile = nil;
                static float bf16f(uint16_t b) {
                    uint32_t u = static_cast<uint32_t>(b) << 16u;
                    float f = 0.0f; std::memcpy(&f, &u, 4);
                    return f;
                }
                double dot(const float* x, uint32_t row) const {
                    const uint32_t KW = K / 8u, G = K / 64u;
                    double acc = 0.0;
                    for (uint32_t g = 0; g < G; ++g) {
                        const double sc = bf16f(s[row * G + g]);
                        const double bi = bf16f(b[row * G + g]);
                        for (uint32_t wi = 0; wi < 8u; ++wi) {
                            const uint32_t wd = w[row * KW + g * 8u + wi];
                            for (uint32_t nib = 0; nib < 8u; ++nib) {
                                acc += (static_cast<double>((wd >> (4u * nib)) & 0xFu) * sc + bi) *
                                       static_cast<double>(x[g * 64u + wi * 8u + nib]);
                            }
                        }
                    }
                    return acc;
                }
            };
            auto make_q4 = [&](uint32_t N, uint32_t K) {
                Q4Mat m{N, K, std::vector<uint32_t>(N * (K / 8u)), std::vector<uint16_t>(N * (K / 64u)), std::vector<uint16_t>(N * (K / 64u)), nil};
                for (auto& wd : m.w) wd = next_u32();
                for (size_t i = 0; i < m.s.size(); ++i) {
                    m.s[i] = bf16_from_f32(0.01f + 0.03f * ((next_u32() & 255u) / 255.0f));
                    m.b[i] = bf16_from_f32(-0.15f + 0.30f * ((next_u32() & 255u) / 255.0f));
                }
                const size_t sz = mi::TileQ4Cache::tile_nbytes(N, K, mi::TileKind::TILE288);
                m.tile = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
                mi::TileQ4Cache::repack_tile288(reinterpret_cast<const uint8_t*>(m.w.data()),
                                                reinterpret_cast<const uint8_t*>(m.s.data()),
                                                reinterpret_cast<const uint8_t*>(m.b.data()),
                                                N, K, reinterpret_cast<uint8_t*>([m.tile contents]));
                return m;
            };
            id<MTLCommandQueue> q = [dev newCommandQueue];
            struct QmmP { uint32_t M, N, K, add_res; };

            // 7a. tfc_q4d_seg4_t288_m8_tn4 (M=5, K=256, segs=[64,64,32,32])
            {
                constexpr uint32_t M = 5u, K = 256u, N0 = 64u, N1 = 64u, N2 = 32u, N3 = 32u;
                Q4Mat m0 = make_q4(N0, K), m1 = make_q4(N1, K), m2 = make_q4(N2, K), m3 = make_q4(N3, K);
                id<MTLBuffer> bx = [dev newBufferWithLength:M * K * 2u options:MTLResourceStorageModeShared];
                __fp16* xp = reinterpret_cast<__fp16*>([bx contents]);
                std::vector<float> xf(M * K);
                for (uint32_t i = 0; i < M * K; ++i) {
                    xp[i] = static_cast<__fp16>(-0.5f + ((next_u32() & 1023u) / 1023.0f));
                    xf[i] = static_cast<float>(xp[i]);
                }
                id<MTLBuffer> by0 = [dev newBufferWithLength:M * N0 * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> by1 = [dev newBufferWithLength:M * N1 * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> by2 = [dev newBufferWithLength:M * N2 * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> by3 = [dev newBufferWithLength:M * N3 * 4u options:MTLResourceStorageModeShared];
                id<MTLComputePipelineState> pso = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                    dev, "test_tfc_q4t", q4dec_lib, "tfc_q4d_seg4_t288_m8_tn4",
                    {{mi::fc::FC_DIM_K, K}, {mi::fc::FC_SEG_N0, N0}, {mi::fc::FC_SEG_N1, N1},
                     {mi::fc::FC_SEG_N2, N2}, {mi::fc::FC_SEG_N3, N3}}, {});
                EXPECT(pso != nil, "failed tfc_q4d_seg4_t288_m8_tn4");
                QmmP qp{M, N0 + N1 + N2 + N3, K, 0u};
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:m0.tile offset:0 atIndex:0]; [enc setBuffer:m1.tile offset:0 atIndex:1];
                [enc setBuffer:m2.tile offset:0 atIndex:2]; [enc setBuffer:m3.tile offset:0 atIndex:3];
                [enc setBuffer:bx offset:0 atIndex:4];
                [enc setBuffer:by0 offset:0 atIndex:5]; [enc setBuffer:by1 offset:0 atIndex:6];
                [enc setBuffer:by2 offset:0 atIndex:7]; [enc setBuffer:by3 offset:0 atIndex:8];
                [enc setBytes:&qp length:sizeof(qp) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake((N0 + N1 + N2 + N3) / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                auto chk = [&](const Q4Mat& mat, id<MTLBuffer> buf, const char* tag) {
                    const float* yp = reinterpret_cast<const float*>([buf contents]);
                    float me = 0.0f;
                    for (uint32_t r = 0; r < M; ++r)
                        for (uint32_t c = 0; c < mat.N; ++c)
                            me = std::max(me, std::fabs(yp[r * mat.N + c] - static_cast<float>(mat.dot(xf.data() + r * K, c))));
                    EXPECT(me < 1e-2f, "seg4_t288 %s max_err=%.5f", tag, me);
                };
                chk(m0, by0, "seg0"); chk(m1, by1, "seg1"); chk(m2, by2, "seg2"); chk(m3, by3, "seg3");
            }

            // 7b. tfc_q4d_out_inj_t288_m8_tn1 (M=5, N=64, K=256, HC=4)
            {
                constexpr uint32_t M = 5u, N = 64u, K = 256u, HC = 4u;
                Q4Mat mw = make_q4(N, K);
                id<MTLBuffer> bx = [dev newBufferWithLength:M * K * 2u options:MTLResourceStorageModeShared];
                id<MTLBuffer> by = [dev newBufferWithLength:M * N * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bh = [dev newBufferWithLength:M * HC * N * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bi = [dev newBufferWithLength:M * HC * 4u options:MTLResourceStorageModeShared];
                __fp16* xp = reinterpret_cast<__fp16*>([bx contents]);
                std::vector<float> xf(M * K), h0(M * HC * N), inj(M * HC);
                for (uint32_t i = 0; i < M * K; ++i) { xp[i] = static_cast<__fp16>(-0.5f + ((next_u32() & 1023u) / 1023.0f)); xf[i] = float(xp[i]); }
                for (uint32_t i = 0; i < M * HC * N; ++i) h0[i] = -1.0f + 2.0f * ((next_u32() & 1023u) / 1023.0f);
                for (uint32_t i = 0; i < M * HC; ++i) inj[i] = 0.2f + 1.5f * ((next_u32() & 1023u) / 1023.0f);
                std::memcpy([bh contents], h0.data(), h0.size() * 4u);
                std::memcpy([bi contents], inj.data(), inj.size() * 4u);
                id<MTLComputePipelineState> pso = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                    dev, "test_tfc_q4t", q4dec_lib, "tfc_q4d_out_inj_t288_m8_tn1",
                    {{mi::fc::FC_DIM_N, N}, {mi::fc::FC_DIM_K, K}, {mi::fc::FC_HC_BRANCHES, HC}}, {});
                EXPECT(pso != nil, "failed tfc_q4d_out_inj_t288_m8_tn1");
                QmmP qp{M, N, K, 0u};
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:mw.tile offset:0 atIndex:0]; [enc setBuffer:bx offset:0 atIndex:1];
                [enc setBuffer:by offset:0 atIndex:2]; [enc setBuffer:bh offset:0 atIndex:3];
                [enc setBuffer:bi offset:0 atIndex:4]; [enc setBytes:&qp length:sizeof(qp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(N / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                const float* yp = reinterpret_cast<const float*>([by contents]);
                const float* hp = reinterpret_cast<const float*>([bh contents]);
                float mey = 0.0f, meh = 0.0f;
                for (uint32_t r = 0; r < M; ++r) {
                    for (uint32_t c = 0; c < N; ++c) {
                        const float ref = static_cast<float>(mw.dot(xf.data() + r * K, c));
                        mey = std::max(mey, std::fabs(yp[r * N + c] - ref));
                        for (uint32_t s = 0; s < HC; ++s) {
                            const size_t ho = (size_t(r) * HC + s) * N + c;
                            meh = std::max(meh, std::fabs(hp[ho] - (h0[ho] + ref * inj[r * HC + s])));
                        }
                    }
                }
                EXPECT(mey < 1e-2f && meh < 2e-2f, "out_inj_t288 err y=%.5f h=%.5f", mey, meh);
            }

            // 7c. tfc_head_t288_max (M=5, N=128, K=256)
            {
                constexpr uint32_t M = 5u, N = 128u, K = 256u;
                Q4Mat mw = make_q4(N, K);
                id<MTLBuffer> bx = [dev newBufferWithLength:M * K * 2u options:MTLResourceStorageModeShared];
                id<MTLBuffer> by = [dev newBufferWithLength:M * N * 4u options:MTLResourceStorageModeShared];
                struct ArgOut { uint32_t idx; float val; };
                id<MTLBuffer> bp = [dev newBufferWithLength:M * (N / 32u) * sizeof(ArgOut) options:MTLResourceStorageModeShared];
                __fp16* xp = reinterpret_cast<__fp16*>([bx contents]);
                std::vector<float> xf(M * K);
                for (uint32_t i = 0; i < M * K; ++i) { xp[i] = static_cast<__fp16>(-0.5f + ((next_u32() & 1023u) / 1023.0f)); xf[i] = float(xp[i]); }
                id<MTLComputePipelineState> pso = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                    dev, "test_tfc_q4t", head_lib, "tfc_head_t288_max",
                    {{mi::fc::FC_DIM_N, N}, {mi::fc::FC_DIM_K, K}}, {});
                EXPECT(pso != nil, "failed tfc_head_t288_max");
                QmmP qp{M, N, K, 0u};
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:mw.tile offset:0 atIndex:0]; [enc setBuffer:bx offset:0 atIndex:1];
                [enc setBuffer:by offset:0 atIndex:2]; [enc setBuffer:bp offset:0 atIndex:3];
                [enc setBytes:&qp length:sizeof(qp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(N / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                const float* yp = reinterpret_cast<const float*>([by contents]);
                const ArgOut* pp = reinterpret_cast<const ArgOut*>([bp contents]);
                float mey = 0.0f;
                for (uint32_t r = 0; r < M; ++r) {
                    for (uint32_t tg = 0; tg < N / 32u; ++tg) {
                        uint32_t bi = 0; float bv = -1e30f;
                        for (uint32_t l = 0; l < 32u; ++l) {
                            const uint32_t gn = tg * 32u + l;
                            const float ref = static_cast<float>(mw.dot(xf.data() + r * K, gn));
                            mey = std::max(mey, std::fabs(yp[r * N + gn] - ref));
                            if (yp[r * N + gn] > bv) { bv = yp[r * N + gn]; bi = gn; }
                        }
                        const ArgOut& ao = pp[r * (N / 32u) + tg];
                        EXPECT(ao.idx == bi && std::fabs(ao.val - bv) < 1e-5f, "head_t288 argmax mismatch r=%u tg=%u", r, tg);
                    }
                }
                EXPECT(mey < 1e-2f, "head_t288 max_err=%.5f", mey);
            }

            // 7d. tfc_hc_down_t288_m8 + tfc_hc_up_t288_m8_ks4_hc4 (M=5, D=256, HC=4, R=64, N_down=68 padded)
            {
                constexpr uint32_t M = 5u, D = 256u, HC = 4u, R = 64u, K = HC * D, N_DN = R + HC;
                constexpr float eps = 1e-6f;
                Q4Mat wdn = make_q4(N_DN, K), wup = make_q4(K, R);
                id<MTLBuffer> bh = [dev newBufferWithLength:M * K * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bwn = [dev newBufferWithLength:K * 2u options:MTLResourceStorageModeShared];
                id<MTLBuffer> ba = [dev newBufferWithLength:M * R * 2u options:MTLResourceStorageModeShared];
                id<MTLBuffer> binj = [dev newBufferWithLength:M * HC * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> brinv = [dev newBufferWithLength:M * HC * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bx = [dev newBufferWithLength:M * D * 2u options:MTLResourceStorageModeShared];
                float* hp = reinterpret_cast<float*>([bh contents]);
                uint16_t* wnp = reinterpret_cast<uint16_t*>([bwn contents]);
                for (uint32_t i = 0; i < M * K; ++i) hp[i] = (-5.0f + 10.0f * ((next_u32() & 1023u) / 1023.0f));
                for (uint32_t i = 0; i < K; ++i) wnp[i] = bf16_from_f32(0.5f + ((next_u32() & 255u) / 255.0f));
                id<MTLComputePipelineState> p_dn = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                    dev, "test_tfc_q4t", hc_lib, "tfc_hc_down_t288_m8",
                    {{mi::fc::FC_DIM_D, D}, {mi::fc::FC_HC_BRANCHES, HC}, {mi::fc::FC_DIM_N, R}},
                    {{mi::fc::FC_ADD_RESIDUAL, true}});
                id<MTLComputePipelineState> p_up = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                    dev, "test_tfc_q4t", hc_lib, "tfc_hc_up_t288_m8_ks4_hc4",
                    {{mi::fc::FC_DIM_D, D}, {mi::fc::FC_HC_BRANCHES, HC}, {mi::fc::FC_DIM_N, R}}, {});
                EXPECT(p_dn != nil && p_up != nil, "failed hc_t288 PSOs");
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                uint32_t m_arg = M; float eps_arg = eps;
                [enc setComputePipelineState:p_dn];
                [enc setBuffer:wdn.tile offset:0 atIndex:0]; [enc setBuffer:bh offset:0 atIndex:1];
                [enc setBuffer:bwn offset:0 atIndex:2]; [enc setBuffer:ba offset:0 atIndex:3];
                [enc setBuffer:binj offset:0 atIndex:4]; [enc setBuffer:brinv offset:0 atIndex:5];
                [enc setBytes:&m_arg length:4 atIndex:6]; [enc setBytes:&eps_arg length:4 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((N_DN + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                [enc setComputePipelineState:p_up];
                [enc setBuffer:wup.tile offset:0 atIndex:0]; [enc setBuffer:ba offset:0 atIndex:1];
                [enc setBuffer:bh offset:0 atIndex:2]; [enc setBuffer:bwn offset:0 atIndex:3];
                [enc setBuffer:brinv offset:0 atIndex:4]; [enc setBuffer:bx offset:0 atIndex:5];
                [enc setBytes:&m_arg length:4 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(D / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                const __fp16* ap = reinterpret_cast<const __fp16*>([ba contents]);
                const float* injp = reinterpret_cast<const float*>([binj contents]);
                const __fp16* xp = reinterpret_cast<const __fp16*>([bx contents]);
                float mea = 0.0f, mei = 0.0f, mex = 0.0f;
                for (uint32_t r = 0; r < M; ++r) {
                    std::vector<float> hn(K);
                    for (uint32_t s = 0; s < HC; ++s) {
                        double sq = 0.0;
                        for (uint32_t d = 0; d < D; ++d) {
                            const double v = hp[r * K + s * D + d];
                            sq += v * v;
                        }
                        const double ri = 1.0 / std::sqrt(sq / double(D) + double(eps));
                        for (uint32_t d = 0; d < D; ++d) {
                            hn[s * D + d] = static_cast<float>(hp[r * K + s * D + d] * ri * f32_from_bf16(wnp[s * D + d]));
                        }
                    }
                    std::vector<float> a_ref(R);
                    for (uint32_t n = 0; n < R; ++n) {
                        a_ref[n] = static_cast<float>(__fp16(silu_d(wdn.dot(hn.data(), n) / double(HC))));
                        mea = std::max(mea, std::fabs(float(ap[r * R + n]) - a_ref[n]));
                    }
                    for (uint32_t s = 0; s < HC; ++s) {
                        const float iref = static_cast<float>(2.0 * sig_d(wdn.dot(hn.data(), R + s) / double(HC)));
                        mei = std::max(mei, std::fabs(injp[r * HC + s] - iref));
                    }
                    for (uint32_t d = 0; d < D; ++d) {
                        double sum = 0.0;
                        for (uint32_t s = 0; s < HC; ++s) {
                            sum += sig_d(wup.dot(a_ref.data(), s * D + d)) * double(hn[s * D + d]);
                        }
                        mex = std::max(mex, std::fabs(float(xp[r * D + d]) - static_cast<float>(sum / double(HC))));
                    }
                }
                EXPECT(mea < 2e-2f && mei < 2e-2f && mex < 2e-2f, "hc_t288 err a=%.5f inj=%.5f x=%.5f", mea, mei, mex);
            }
            std::printf("test_tfc_shaders: Qwen4 Tile288 GPU vs CPU parity (seg4, out_inj, head_max, hc_down+up) OK\n");
        }

        return (g_fails == 0) ? 0 : 1;
    }
}
