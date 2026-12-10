// Offline TFC shader suite verification:
//  1. Pure-C++20 shape predicates & FC argument builders (mi::linear_roles.hpp).
//  2. Load EVERY embedded precompiled .metallib archive with zero runtime Metal source compilation.
//  3. Specialize all 12 SwiGLU roles, all 22 Linear roles, fused MLP reducers/norms, and utilities from tfc_linear_m30.metallib.
//  4. Verify AGX SRAM / threadgroup occupancy gates (e.g. tfc_q4d_gdn_core_m1 <= 2560 B vs m8).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "bitscreen_head.hpp"
#include "engine_rt.hpp"
#include "linear_roles.hpp"
#include "metal_ctx.hpp"
#include "mometal_fc.h"
#include "mtl4_bridge.hpp"
#include "qwen4_parts.hpp"
#include "tile_cache.hpp"

#include <algorithm>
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
        id<MTLLibrary> moe_lib = nil;
        id<MTLLibrary> df_lib = nil;
        id<MTLLibrary> uattn_lib = nil;
        for (const char* name : kMetallibs) {
            id<MTLLibrary> lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, name);
            EXPECT(lib != nil, "failed to load embedded metallib %s", name);
            if (std::string(name) == "tfc_linear_m30.metallib") lin_lib = lib;
            if (std::string(name) == "tfc_q4dec_m30.metallib") q4dec_lib = lib;
            if (std::string(name) == "tfc_head_m30.metallib") head_lib = lib;
            if (std::string(name) == "tfc_hc_ple_m30.metallib") hc_lib = lib;
            if (std::string(name) == "tfc_moe_m30.metallib") moe_lib = lib;
            if (std::string(name) == "dflash_m30.metallib") df_lib = lib;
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

        // 8. Calibrated mixed-precision GPU vs CPU FP32 parity: Q4_g32, BF16 HC, and Q8_g32 LM Head / DFlash Head.
        if (lin_lib != nil && q4dec_lib != nil && head_lib != nil && hc_lib != nil && moe_lib != nil && df_lib != nil) {
            uint32_t rng = 0x51A7C0DEu;
            auto next_u32 = [&]() -> uint32_t {
                rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                return rng;
            };
            auto bf16_from_f32 = [](float f) -> uint16_t {
                uint32_t u; std::memcpy(&u, &f, 4); return static_cast<uint16_t>(u >> 16);
            };
            static auto f32_from_bf16 = [](uint16_t b) -> float {
                uint32_t u = static_cast<uint32_t>(b) << 16; float f; std::memcpy(&f, &u, 4); return f;
            };
            auto silu_d = [](double x) -> double { return (x > -80.0) ? (x / (1.0 + std::exp(-x))) : 0.0; };
            auto sig_d  = [](double x) -> double { return (x <= -80.0) ? 0.0 : ((x >= 80.0) ? 1.0 : 1.0 / (1.0 + std::exp(-x))); };

            struct Q4G32Mat {
                uint32_t N, K;
                std::vector<uint32_t> w;
                std::vector<uint16_t> s, b;
                id<MTLBuffer> bw, bs, bb;
                double dot(const float* x, uint32_t row) const {
                    const uint32_t kw = K >> 3, kg = K >> 5;
                    double acc = 0.0;
                    for (uint32_t g = 0; g < kg; ++g) {
                        const double sc = f32_from_bf16(s[row * kg + g]);
                        const double bi = f32_from_bf16(b[row * kg + g]);
                        for (uint32_t wi = 0; wi < 4u; ++wi) {
                            const uint32_t word = w[row * kw + g * 4u + wi];
                            for (uint32_t nib = 0; nib < 8u; ++nib) {
                                acc += (double((word >> (4u * nib)) & 0xFu) * sc + bi) * double(x[g * 32u + wi * 8u + nib]);
                            }
                        }
                    }
                    return acc;
                }
            };
            auto make_q4_g32 = [&](uint32_t N, uint32_t K) -> Q4G32Mat {
                Q4G32Mat m{N, K, {}, {}, {}, nil, nil, nil};
                const uint32_t kw = K >> 3, kg = K >> 5;
                m.w.resize(size_t(N) * kw);
                m.s.resize(size_t(N) * kg);
                m.b.resize(size_t(N) * kg);
                for (auto& v : m.w) v = next_u32();
                for (size_t i = 0; i < m.s.size(); ++i) {
                    m.s[i] = bf16_from_f32(0.005f + 0.025f * ((next_u32() & 255u) / 255.0f));
                    m.b[i] = bf16_from_f32(-0.18f + 0.36f * ((next_u32() & 255u) / 255.0f));
                }
                m.bw = [dev newBufferWithBytes:m.w.data() length:m.w.size() * 4u options:MTLResourceStorageModeShared];
                m.bs = [dev newBufferWithBytes:m.s.data() length:m.s.size() * 2u options:MTLResourceStorageModeShared];
                m.bb = [dev newBufferWithBytes:m.b.data() length:m.b.size() * 2u options:MTLResourceStorageModeShared];
                return m;
            };

            struct Q8G32Mat {
                uint32_t N, K;
                std::vector<uint32_t> w;
                std::vector<uint16_t> s, b;
                id<MTLBuffer> bw, bs, bb;
                double dot(const float* x, uint32_t row) const {
                    const uint32_t kw = K >> 2, kg = K >> 5;
                    double acc = 0.0;
                    for (uint32_t g = 0; g < kg; ++g) {
                        const double sc = f32_from_bf16(s[row * kg + g]);
                        const double bi = f32_from_bf16(b[row * kg + g]);
                        for (uint32_t wi = 0; wi < 8u; ++wi) {
                            const uint32_t word = w[row * kw + g * 8u + wi];
                            for (uint32_t bi_i = 0; bi_i < 4u; ++bi_i) {
                                acc += (double((word >> (8u * bi_i)) & 0xFFu) * sc + bi) * double(x[g * 32u + wi * 4u + bi_i]);
                            }
                        }
                    }
                    return acc;
                }
            };
            auto make_q8_g32 = [&](uint32_t N, uint32_t K) -> Q8G32Mat {
                Q8G32Mat m{N, K, {}, {}, {}, nil, nil, nil};
                const uint32_t kw = K >> 2, kg = K >> 5;
                m.w.resize(size_t(N) * kw);
                m.s.resize(size_t(N) * kg);
                m.b.resize(size_t(N) * kg);
                for (auto& v : m.w) v = next_u32();
                for (size_t i = 0; i < m.s.size(); ++i) {
                    m.s[i] = bf16_from_f32(0.0005f + 0.003f * ((next_u32() & 255u) / 255.0f));
                    m.b[i] = bf16_from_f32(-0.4f + 0.8f * ((next_u32() & 255u) / 255.0f));
                }
                m.bw = [dev newBufferWithBytes:m.w.data() length:m.w.size() * 4u options:MTLResourceStorageModeShared];
                m.bs = [dev newBufferWithBytes:m.s.data() length:m.s.size() * 2u options:MTLResourceStorageModeShared];
                m.bb = [dev newBufferWithBytes:m.b.data() length:m.b.size() * 2u options:MTLResourceStorageModeShared];
                return m;
            };

            struct Bf16Mat {
                uint32_t N, K;
                std::vector<uint16_t> w;
                id<MTLBuffer> bw;
                double dot(const float* x, uint32_t row) const {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < K; ++k) acc += double(f32_from_bf16(w[size_t(row) * K + k])) * double(x[k]);
                    return acc;
                }
            };
            auto make_bf16 = [&](uint32_t N, uint32_t K, float scale = 0.12f) -> Bf16Mat {
                Bf16Mat m{N, K, {}, nil};
                m.w.resize(size_t(N) * K);
                for (size_t i = 0; i < m.w.size(); ++i) {
                    m.w[i] = bf16_from_f32(scale * (-1.0f + 2.0f * ((next_u32() & 1023u) / 1023.0f)));
                }
                m.bw = [dev newBufferWithBytes:m.w.data() length:m.w.size() * 2u options:MTLResourceStorageModeShared];
                return m;
            };

            id<MTLCommandQueue> q = [dev newCommandQueue];
            struct QmmP { uint32_t M, N, K, add_res; };

            // 8a. Q4_g32 Linear (GEMV1, NB1 MMA, NB2 MMA, 64x64 Tiled) + SwiGLU (GEMV1, NB1, Tiled)
            {
                constexpr uint32_t N = 128u, K = 256u, MAX_M = 70u;
                Q4G32Mat m0 = make_q4_g32(N, K), m1 = make_q4_g32(N, K);
                id<MTLBuffer> bx = [dev newBufferWithLength:MAX_M * K * 2u options:MTLResourceStorageModeShared];
                id<MTLBuffer> by = [dev newBufferWithLength:MAX_M * N * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> byh = [dev newBufferWithLength:MAX_M * N * 2u options:MTLResourceStorageModeShared];
                __fp16* xp = reinterpret_cast<__fp16*>([bx contents]);
                std::vector<float> xf(MAX_M * K);
                for (uint32_t i = 0; i < MAX_M * K; ++i) {
                    xp[i] = static_cast<__fp16>(-0.5f + ((next_u32() & 1023u) / 1023.0f));
                    xf[i] = float(xp[i]);
                }
                const std::vector<std::pair<uint32_t, uint32_t>> nk_g32 = {
                    {mi::fc::FC_DIM_N, N}, {mi::fc::FC_DIM_K, K}, {mi::fc::FC_GROUP_SIZE, 32u}
                };
                const uint32_t ms[] = {1u, 5u, 13u, 70u};
                const char* fns[] = {"tfc_lin_gemv1_store", "tfc_lin_nb1_store", "tfc_lin_nb2_store", "tfc_lin_tiled_store"};
                for (int ci = 0; ci < 4; ++ci) {
                    const uint32_t M = ms[ci];
                    id<MTLComputePipelineState> pso = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                        dev, "test_tfc_g32", lin_lib, fns[ci], nk_g32, {{mi::fc::FC_ALIGNED16, true}});
                    EXPECT(pso != nil, "failed g32 %s", fns[ci]);
                    QmmP qp{M, N, K, 0u};
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:m0.bw offset:0 atIndex:0]; [enc setBuffer:m0.bs offset:0 atIndex:1];
                    [enc setBuffer:m0.bb offset:0 atIndex:2]; [enc setBuffer:bx offset:0 atIndex:3];
                    [enc setBuffer:by offset:0 atIndex:4];
                    if (ci > 0) [enc setBytes:&qp length:sizeof(qp) atIndex:5];
                    MTLSize grid, tg = MTLSizeMake(256, 1, 1);
                    if (ci == 0)      { grid = MTLSizeMake(N / 8u, 1, 1); tg = MTLSizeMake(32, 4, 1); }
                    else if (ci == 1) { grid = MTLSizeMake(N / 32u, 1, 1); }
                    else if (ci == 2) { grid = MTLSizeMake(N / 32u, (M + 15u) / 16u, 1); }
                    else              { grid = MTLSizeMake(N / 64u, (M + 63u) / 64u, 1); tg = MTLSizeMake(128, 1, 1); }
                    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    const float* yp = reinterpret_cast<const float*>([by contents]);
                    float me = 0.0f;
                    for (uint32_t r = 0; r < M; ++r)
                        for (uint32_t c = 0; c < N; ++c)
                            me = std::max(me, std::fabs(yp[r * N + c] - static_cast<float>(m0.dot(xf.data() + r * K, c))));
                    EXPECT(me < 1e-2f, "g32 %s (M=%u) max_err=%.5f", fns[ci], M, me);
                }
                const uint32_t sms[] = {1u, 5u, 70u};
                const char* sfns[] = {"tfc_sw_gemv1", "tfc_sw_nb1", "tfc_sw_tiled"};
                for (int ci = 0; ci < 3; ++ci) {
                    const uint32_t M = sms[ci];
                    id<MTLComputePipelineState> pso = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                        dev, "test_tfc_g32", lin_lib, sfns[ci], nk_g32, {{mi::fc::FC_ALIGNED16, true}});
                    EXPECT(pso != nil, "failed g32 %s", sfns[ci]);
                    QmmP qp{M, N, K, 0u};
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:m0.bw offset:0 atIndex:0]; [enc setBuffer:m0.bs offset:0 atIndex:1]; [enc setBuffer:m0.bb offset:0 atIndex:2];
                    [enc setBuffer:m1.bw offset:0 atIndex:3]; [enc setBuffer:m1.bs offset:0 atIndex:4]; [enc setBuffer:m1.bb offset:0 atIndex:5];
                    [enc setBuffer:bx offset:0 atIndex:6]; [enc setBuffer:byh offset:0 atIndex:7];
                    if (ci > 0) [enc setBytes:&qp length:sizeof(qp) atIndex:8];
                    MTLSize grid, tg = MTLSizeMake(256, 1, 1);
                    if (ci == 0)      { grid = MTLSizeMake(N / 8u, 1, 1); tg = MTLSizeMake(32, 4, 1); }
                    else if (ci == 1) { grid = MTLSizeMake(N / 16u, 1, 1); }
                    else              { grid = MTLSizeMake(N / 32u, (M + 63u) / 64u, 1); tg = MTLSizeMake(128, 1, 1); }
                    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    const __fp16* yhp = reinterpret_cast<const __fp16*>([byh contents]);
                    float me = 0.0f;
                    for (uint32_t r = 0; r < M; ++r)
                        for (uint32_t c = 0; c < N; ++c) {
                            const double g = m0.dot(xf.data() + r * K, c), u = m1.dot(xf.data() + r * K, c);
                            me = std::max(me, std::fabs(float(yhp[r * N + c]) - static_cast<float>(silu_d(g) * u)));
                        }
                    EXPECT(me < 2e-2f, "g32 %s (M=%u) max_err=%.5f", sfns[ci], M, me);
                }
            }

            // 8b. Q4_g32 Qwen4 Decode Fused (seg4_m8_tn2, mma_out_inj_m8_tn2, ab_proj8, ab_proj16)
            {
                constexpr uint32_t M = 5u, K = 256u, N0 = 64u, N1 = 32u, N2 = 16u, N3 = 16u;
                Q4G32Mat m0 = make_q4_g32(N0, K), m1 = make_q4_g32(N1, K), m2 = make_q4_g32(N2, K), m3 = make_q4_g32(N3, K);
                id<MTLBuffer> bx = [dev newBufferWithLength:13u * K * 2u options:MTLResourceStorageModeShared];
                id<MTLBuffer> by0 = [dev newBufferWithLength:M * N0 * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> by1 = [dev newBufferWithLength:M * N1 * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> by2 = [dev newBufferWithLength:13u * N2 * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> by3 = [dev newBufferWithLength:13u * N3 * 4u options:MTLResourceStorageModeShared];
                __fp16* xp = reinterpret_cast<__fp16*>([bx contents]);
                std::vector<float> xf(13u * K);
                for (uint32_t i = 0; i < 13u * K; ++i) { xp[i] = static_cast<__fp16>(-0.5f + ((next_u32() & 1023u) / 1023.0f)); xf[i] = float(xp[i]); }
                id<MTLComputePipelineState> p_seg = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                    dev, "test_tfc_g32", q4dec_lib, "tfc_q4d_seg4_m8_tn2",
                    {{mi::fc::FC_DIM_K, K}, {mi::fc::FC_SEG_N0, N0}, {mi::fc::FC_SEG_N1, N1},
                     {mi::fc::FC_SEG_N2, N2}, {mi::fc::FC_SEG_N3, N3}, {mi::fc::FC_GROUP_SIZE, 32u}}, {});
                EXPECT(p_seg != nil, "failed g32 tfc_q4d_seg4_m8_tn2");
                QmmP qp{M, N0 + N1 + N2 + N3, K, 0u};
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_seg];
                [enc setBuffer:m0.bw offset:0 atIndex:0]; [enc setBuffer:m0.bs offset:0 atIndex:1]; [enc setBuffer:m0.bb offset:0 atIndex:2];
                [enc setBuffer:m1.bw offset:0 atIndex:3]; [enc setBuffer:m1.bs offset:0 atIndex:4]; [enc setBuffer:m1.bb offset:0 atIndex:5];
                [enc setBuffer:m2.bw offset:0 atIndex:6]; [enc setBuffer:m2.bs offset:0 atIndex:7]; [enc setBuffer:m2.bb offset:0 atIndex:8];
                [enc setBuffer:m3.bw offset:0 atIndex:9]; [enc setBuffer:m3.bs offset:0 atIndex:10]; [enc setBuffer:m3.bb offset:0 atIndex:11];
                [enc setBuffer:bx offset:0 atIndex:12];
                [enc setBuffer:by0 offset:0 atIndex:13]; [enc setBuffer:by1 offset:0 atIndex:14];
                [enc setBuffer:by2 offset:0 atIndex:15]; [enc setBuffer:by3 offset:0 atIndex:16];
                [enc setBytes:&qp length:sizeof(qp) atIndex:17];
                [enc dispatchThreadgroups:MTLSizeMake((N0 + N1 + N2 + N3) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                auto chk = [&](const Q4G32Mat& mm, id<MTLBuffer> buf, uint32_t rows, const char* tag) {
                    const float* yp = reinterpret_cast<const float*>([buf contents]);
                    float me = 0.0f;
                    for (uint32_t r = 0; r < rows; ++r)
                        for (uint32_t c = 0; c < mm.N; ++c)
                            me = std::max(me, std::fabs(yp[r * mm.N + c] - static_cast<float>(mm.dot(xf.data() + r * K, c))));
                    EXPECT(me < 1e-2f, "g32 %s max_err=%.5f", tag, me);
                };
                chk(m0, by0, M, "seg4_0"); chk(m1, by1, M, "seg4_1"); chk(m2, by2, M, "seg4_2"); chk(m3, by3, M, "seg4_3");

                // ab_proj8 (M=5) and ab_proj16 (M=13)
                for (int mode = 0; mode < 2; ++mode) {
                    const uint32_t rows = (mode == 0) ? 5u : 13u;
                    id<MTLComputePipelineState> p_ab = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                        dev, "test_tfc_g32", head_lib, mode == 0 ? "tfc_ab_proj8" : "tfc_ab_proj16",
                        {{mi::fc::FC_DIM_N, N2}, {mi::fc::FC_DIM_K, K}, {mi::fc::FC_GROUP_SIZE, 32u}}, {});
                    EXPECT(p_ab != nil, "failed g32 ab_proj");
                    QmmP qp_ab{rows, N2, K, 0u};
                    id<MTLCommandBuffer> cb2 = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
                    [enc2 setComputePipelineState:p_ab];
                    [enc2 setBuffer:m2.bw offset:0 atIndex:0]; [enc2 setBuffer:m2.bs offset:0 atIndex:1]; [enc2 setBuffer:m2.bb offset:0 atIndex:2];
                    [enc2 setBuffer:m3.bw offset:0 atIndex:3]; [enc2 setBuffer:m3.bs offset:0 atIndex:4]; [enc2 setBuffer:m3.bb offset:0 atIndex:5];
                    [enc2 setBuffer:bx offset:0 atIndex:6]; [enc2 setBuffer:by2 offset:0 atIndex:7]; [enc2 setBuffer:by3 offset:0 atIndex:8];
                    [enc2 setBytes:&qp_ab length:sizeof(qp_ab) atIndex:9];
                    [enc2 dispatchThreadgroups:MTLSizeMake(2u * (N2 / 8u), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc2 endEncoding]; [cb2 commit]; [cb2 waitUntilCompleted];
                    chk(m2, by2, rows, mode == 0 ? "ab8_0" : "ab16_0");
                    chk(m3, by3, rows, mode == 0 ? "ab8_1" : "ab16_1");
                }
            }

            // 8c. BF16 HyperConnections (M=1, M=5 Register-MMA, M=70 Tiled sk=1 & sk=2)
            {
                constexpr uint32_t D = 256u, HC = 4u, R = 64u, K = HC * D, N_DN = R + HC, MAX_M = 70u;
                Bf16Mat wdn = make_bf16(N_DN, K, 0.08f), wup = make_bf16(K, R, 0.15f);
                id<MTLBuffer> bno = [dev newBufferWithLength:MAX_M * K * 2u options:MTLResourceStorageModeShared];
                id<MTLBuffer> ba  = [dev newBufferWithLength:MAX_M * R * 2u options:MTLResourceStorageModeShared];
                id<MTLBuffer> binj = [dev newBufferWithLength:MAX_M * HC * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bx  = [dev newBufferWithLength:MAX_M * D * 2u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bp  = [dev newBufferWithLength:2u * MAX_M * R * 4u options:MTLResourceStorageModeShared];
                __fp16* nop = reinterpret_cast<__fp16*>([bno contents]);
                std::vector<float> nof(MAX_M * K);
                for (uint32_t i = 0; i < MAX_M * K; ++i) {
                    nop[i] = static_cast<__fp16>(-1.0f + 2.0f * ((next_u32() & 1023u) / 1023.0f));
                    nof[i] = float(nop[i]);
                }
                const std::vector<std::pair<uint32_t, uint32_t>> u32_hc = {
                    {mi::fc::FC_DIM_D, D}, {mi::fc::FC_HC_BRANCHES, HC}, {mi::fc::FC_DIM_N, R}
                };
                auto verify_hc = [&](uint32_t M, const char* tag) {
                    const __fp16* ap = reinterpret_cast<const __fp16*>([ba contents]);
                    const float* ip = reinterpret_cast<const float*>([binj contents]);
                    const __fp16* xp = reinterpret_cast<const __fp16*>([bx contents]);
                    float mea = 0.0f, mei = 0.0f, mex = 0.0f;
                    for (uint32_t r = 0; r < M; ++r) {
                        std::vector<float> a_ref(R);
                        for (uint32_t n = 0; n < R; ++n) {
                            a_ref[n] = static_cast<float>(__fp16(silu_d(wdn.dot(nof.data() + r * K, n) / double(HC))));
                            mea = std::max(mea, std::fabs(float(ap[r * R + n]) - a_ref[n]));
                        }
                        for (uint32_t s = 0; s < HC; ++s) {
                            const float iref = static_cast<float>(2.0 * sig_d(wdn.dot(nof.data() + r * K, R + s) / double(HC)));
                            mei = std::max(mei, std::fabs(ip[r * HC + s] - iref));
                        }
                        for (uint32_t d = 0; d < D; ++d) {
                            double sum = 0.0;
                            for (uint32_t s = 0; s < HC; ++s) sum += sig_d(wup.dot(a_ref.data(), s * D + d)) * double(nof[r * K + s * D + d]);
                            mex = std::max(mex, std::fabs(float(xp[r * D + d]) - static_cast<float>(sum / double(HC))));
                        }
                    }
                    EXPECT(mea < 1e-2f && mei < 1e-2f && mex < 1e-2f, "bf16_hc %s err a=%.5f inj=%.5f x=%.5f", tag, mea, mei, mex);
                };

                // M = 1
                {
                    id<MTLComputePipelineState> pd = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                        dev, "test_tfc_g32", hc_lib, "tfc_hc_down_bf16_m1", u32_hc, {{mi::fc::FC_ADD_RESIDUAL, true}});
                    id<MTLComputePipelineState> pu = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                        dev, "test_tfc_g32", hc_lib, "tfc_hc_up_bf16_m1", u32_hc, {});
                    EXPECT(pd != nil && pu != nil, "failed bf16 hc m1 PSOs");
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pd];
                    [enc setBuffer:wdn.bw offset:0 atIndex:0]; [enc setBuffer:bno offset:0 atIndex:1];
                    [enc setBuffer:ba offset:0 atIndex:2]; [enc setBuffer:binj offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((N_DN + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:pu];
                    [enc setBuffer:wup.bw offset:0 atIndex:0]; [enc setBuffer:ba offset:0 atIndex:1];
                    [enc setBuffer:bno offset:0 atIndex:2]; [enc setBuffer:bx offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(D / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    verify_hc(1u, "m1");
                }
                // M = 5
                {
                    uint32_t m_arg = 5u;
                    id<MTLComputePipelineState> pd = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                        dev, "test_tfc_g32", hc_lib, "tfc_hc_down_bf16_m8", u32_hc, {{mi::fc::FC_ADD_RESIDUAL, true}});
                    id<MTLComputePipelineState> pu = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                        dev, "test_tfc_g32", hc_lib, "tfc_hc_up_bf16_m8_ks1_hc4", u32_hc, {});
                    EXPECT(pd != nil && pu != nil, "failed bf16 hc m8 PSOs");
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pd];
                    [enc setBuffer:wdn.bw offset:0 atIndex:0]; [enc setBuffer:bno offset:0 atIndex:1];
                    [enc setBuffer:ba offset:0 atIndex:2]; [enc setBuffer:binj offset:0 atIndex:3];
                    [enc setBytes:&m_arg length:4 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((N_DN + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                    [enc setComputePipelineState:pu];
                    [enc setBuffer:wup.bw offset:0 atIndex:0]; [enc setBuffer:ba offset:0 atIndex:1];
                    [enc setBuffer:bno offset:0 atIndex:2]; [enc setBuffer:bx offset:0 atIndex:3];
                    [enc setBytes:&m_arg length:4 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(D / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    verify_hc(5u, "m8");
                }
                // M = 5 zero-smem Up (tfc_hc_up_bf16_m8_nosmem_hc4, aligned & unaligned)
                for (bool a16 : {false, true}) {
                    uint32_t m_arg = 5u;
                    id<MTLComputePipelineState> pd = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                        dev, "test_tfc_g32", hc_lib, "tfc_hc_down_bf16_m8", u32_hc,
                        {{mi::fc::FC_ALIGNED16, a16}, {mi::fc::FC_ADD_RESIDUAL, true}});
                    id<MTLComputePipelineState> pu = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                        dev, "test_tfc_g32", hc_lib, "tfc_hc_up_bf16_m8_nosmem_hc4", u32_hc,
                        {{mi::fc::FC_ALIGNED16, a16}});
                    EXPECT(pd != nil && pu != nil, "failed bf16 hc m8 nosmem PSOs");
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pd];
                    [enc setBuffer:wdn.bw offset:0 atIndex:0]; [enc setBuffer:bno offset:0 atIndex:1];
                    [enc setBuffer:ba offset:0 atIndex:2]; [enc setBuffer:binj offset:0 atIndex:3];
                    [enc setBytes:&m_arg length:4 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((N_DN + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                    [enc setComputePipelineState:pu];
                    [enc setBuffer:wup.bw offset:0 atIndex:0]; [enc setBuffer:ba offset:0 atIndex:1];
                    [enc setBuffer:bno offset:0 atIndex:2]; [enc setBuffer:bx offset:0 atIndex:3];
                    [enc setBytes:&m_arg length:4 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(D / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    verify_hc(5u, a16 ? "m8_nosmem_a16" : "m8_nosmem_u");
                }
                // Fused M = 1 (tfc_hc_downv_bf16_m1 + tfc_hc_upv_bf16_m1) at R=256, D=1024 (real fast path!)
                {
                    constexpr uint32_t DF = 1024u, HCF = 4u, RF = 256u, KF = HCF * DF, NF = RF + HCF;
                    const float eps = 1e-6f;
                    Bf16Mat wdnf = make_bf16(NF, KF, 0.05f), wupf = make_bf16(KF, RF, 0.1f), wnf = make_bf16(1u, KF, 1.0f);
                    id<MTLBuffer> bhf    = [dev newBufferWithLength:KF * 4u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> baf    = [dev newBufferWithLength:RF * 2u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> brinvf = [dev newBufferWithLength:HCF * 4u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> binjf  = [dev newBufferWithLength:HCF * 4u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bxf    = [dev newBufferWithLength:DF * 2u options:MTLResourceStorageModeShared];
                    float* hp = reinterpret_cast<float*>([bhf contents]);
                    for (uint32_t i = 0; i < KF; ++i) hp[i] = -1.0f + 2.0f * ((next_u32() & 1023u) / 1023.0f);
                    // CPU reference for fused norm + down + up
                    std::vector<float> no_ref(KF);
                    for (uint32_t s = 0; s < HCF; ++s) {
                        double sq = 0.0;
                        for (uint32_t c = 0; c < DF; ++c) sq += double(hp[s * DF + c]) * double(hp[s * DF + c]);
                        const double rinv = 1.0 / std::sqrt(sq / double(DF) + double(eps));
                        for (uint32_t c = 0; c < DF; ++c) no_ref[s * DF + c] = float(double(hp[s * DF + c]) * rinv * double(f32_from_bf16(wnf.w[s * DF + c])));
                    }
                    std::vector<float> a_ref(RF), inj_ref(HCF), x_ref(DF);
                    for (uint32_t n = 0; n < RF; ++n) a_ref[n] = float(__fp16(silu_d(wdnf.dot(no_ref.data(), n) / double(HCF))));
                    for (uint32_t s = 0; s < HCF; ++s) inj_ref[s] = float(2.0 * sig_d(wdnf.dot(no_ref.data(), RF + s) / double(HCF)));
                    for (uint32_t d = 0; d < DF; ++d) {
                        double sum = 0.0;
                        for (uint32_t s = 0; s < HCF; ++s) sum += sig_d(wupf.dot(a_ref.data(), s * DF + d)) * double(no_ref[s * DF + d]);
                        x_ref[d] = float(sum / double(HCF));
                    }
                    const std::vector<std::pair<uint32_t, uint32_t>> u32_f = {
                        {mi::fc::FC_DIM_D, DF}, {mi::fc::FC_HC_BRANCHES, HCF}, {mi::fc::FC_DIM_N, RF}
                    };
                    for (bool a16 : {false, true}) {
                        id<MTLComputePipelineState> pd = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                            dev, "test_tfc_g32", hc_lib, "tfc_hc_downv_bf16_m1", u32_f,
                            {{mi::fc::FC_ALIGNED16, a16}, {mi::fc::FC_ADD_RESIDUAL, true}});
                        id<MTLComputePipelineState> pu = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                            dev, "test_tfc_g32", hc_lib, "tfc_hc_upv_bf16_m1", u32_f,
                            {{mi::fc::FC_ALIGNED16, a16}});
                        EXPECT(pd != nil && pu != nil, "failed bf16 hc fused m1 PSOs");
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pd];
                        [enc setBuffer:wdnf.bw offset:0 atIndex:0]; [enc setBuffer:bhf offset:0 atIndex:1];
                        [enc setBuffer:wnf.bw offset:0 atIndex:2]; [enc setBuffer:baf offset:0 atIndex:3];
                        [enc setBuffer:brinvf offset:0 atIndex:4]; [enc setBuffer:binjf offset:0 atIndex:5];
                        [enc setBytes:&eps length:4 atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake((NF + 1u) / 2u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc setComputePipelineState:pu];
                        [enc setBuffer:wupf.bw offset:0 atIndex:0]; [enc setBuffer:baf offset:0 atIndex:1];
                        [enc setBuffer:bhf offset:0 atIndex:2]; [enc setBuffer:wnf.bw offset:0 atIndex:3];
                        [enc setBuffer:brinvf offset:0 atIndex:4]; [enc setBuffer:bxf offset:0 atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(DF / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        const __fp16* ap = reinterpret_cast<const __fp16*>([baf contents]);
                        const float* ip = reinterpret_cast<const float*>([binjf contents]);
                        const __fp16* xp = reinterpret_cast<const __fp16*>([bxf contents]);
                        float mea = 0.0f, mei = 0.0f, mex = 0.0f;
                        for (uint32_t n = 0; n < RF; ++n) mea = std::max(mea, std::fabs(float(ap[n]) - a_ref[n]));
                        for (uint32_t s = 0; s < HCF; ++s) mei = std::max(mei, std::fabs(ip[s] - inj_ref[s]));
                        for (uint32_t d = 0; d < DF; ++d) mex = std::max(mex, std::fabs(float(xp[d]) - x_ref[d]));
                        EXPECT(mea < 1e-2f && mei < 1e-2f && mex < 1e-2f,
                               "bf16_hc fused_m1(%d) err a=%.5f inj=%.5f x=%.5f", a16 ? 1 : 0, mea, mei, mex);
                    }
                    // Apple9 Metal 3.1 BF16 HC parity: M=1 stream-split + M=5 & M=8 simdgroup_bfloat8x8 (combine=true/false, a16=0/1)
                    if (@available(macOS 14.0, *)) {
                        if ([dev supportsFamily:MTLGPUFamilyApple9]) {
                            id<MTLLibrary> hc_lib31 = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_hc_ple_m31.metallib");
                            EXPECT(hc_lib31 != nil, "failed tfc_hc_ple_m31.metallib");
                            const uint32_t NF_STRIDE = (NF + 3u) & ~3u;
                            id<MTLBuffer> bapf = [dev newBufferWithLength:HCF * NF_STRIDE * 4u options:MTLResourceStorageModeShared];
                            for (bool comb : {true, false}) {
                                const uint32_t N_cur = RF + (comb ? HCF : 0u);
                                for (bool a16 : {false, true}) {
                                    id<MTLComputePipelineState> pd = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                                        dev, "test_tfc_g32_m31", hc_lib31, "tfc_hc_downv_bf16_st_m1", u32_f,
                                        {{mi::fc::FC_ALIGNED16, a16}, {mi::fc::FC_ADD_RESIDUAL, comb}});
                                    id<MTLComputePipelineState> pu = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                                        dev, "test_tfc_g32_m31", hc_lib31, "tfc_hc_upv_bf16_fap_m1", u32_f,
                                        {{mi::fc::FC_ALIGNED16, a16}, {mi::fc::FC_ADD_RESIDUAL, comb}});
                                    EXPECT(pd != nil && pu != nil, "failed bf16 hc m31 st_m1 PSOs");
                                    std::memset([binjf contents], 0, HCF * 4u);
                                    std::memset([bxf contents], 0, DF * 2u);
                                    id<MTLCommandBuffer> cb = [q commandBuffer];
                                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                                    [enc setComputePipelineState:pd];
                                    [enc setBuffer:wdnf.bw offset:0 atIndex:0]; [enc setBuffer:bhf offset:0 atIndex:1];
                                    [enc setBuffer:wnf.bw offset:0 atIndex:2]; [enc setBuffer:bapf offset:0 atIndex:3];
                                    [enc setBuffer:brinvf offset:0 atIndex:4]; [enc setBytes:&eps length:4 atIndex:5];
                                    [enc dispatchThreadgroups:MTLSizeMake((N_cur + 3u) / 4u, HCF, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                    [enc setComputePipelineState:pu];
                                    [enc setBuffer:wupf.bw offset:0 atIndex:0]; [enc setBuffer:bapf offset:0 atIndex:1];
                                    [enc setBuffer:bhf offset:0 atIndex:2]; [enc setBuffer:wnf.bw offset:0 atIndex:3];
                                    [enc setBuffer:brinvf offset:0 atIndex:4]; [enc setBuffer:bxf offset:0 atIndex:5];
                                    [enc setBuffer:binjf offset:0 atIndex:6];
                                    [enc dispatchThreadgroups:MTLSizeMake(DF / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                                    const float* ip = reinterpret_cast<const float*>([binjf contents]);
                                    const __fp16* xp = reinterpret_cast<const __fp16*>([bxf contents]);
                                    float mei = 0.0f, mex = 0.0f;
                                    if (comb) {
                                        for (uint32_t s = 0; s < HCF; ++s) mei = std::max(mei, std::fabs(ip[s] - inj_ref[s]));
                                    }
                                    for (uint32_t d = 0; d < DF; ++d) mex = std::max(mex, std::fabs(float(xp[d]) - x_ref[d]));
                                    EXPECT(mei < 1e-2f && mex < 1e-2f,
                                           "bf16_hc m31 st_m1(comb=%d,a16=%d) err inj=%.5f x=%.5f", comb ? 1 : 0, a16 ? 1 : 0, mei, mex);
                                }
                            }
                            // M = 5 and M = 8 fused simdgroup_bfloat8x8 downv + upv
                            constexpr uint32_t M_MAX = 8u;
                            id<MTLBuffer> bh8    = [dev newBufferWithLength:M_MAX * KF * 4u options:MTLResourceStorageModeShared];
                            id<MTLBuffer> ba8    = [dev newBufferWithLength:M_MAX * RF * 2u options:MTLResourceStorageModeShared];
                            id<MTLBuffer> brinv8 = [dev newBufferWithLength:M_MAX * HCF * 4u options:MTLResourceStorageModeShared];
                            id<MTLBuffer> binj8  = [dev newBufferWithLength:M_MAX * HCF * 4u options:MTLResourceStorageModeShared];
                            id<MTLBuffer> bx8    = [dev newBufferWithLength:M_MAX * DF * 2u options:MTLResourceStorageModeShared];
                            float* h8p = reinterpret_cast<float*>([bh8 contents]);
                            for (uint32_t i = 0; i < M_MAX * KF; ++i) h8p[i] = -1.0f + 2.0f * ((next_u32() & 1023u) / 1023.0f);
                            std::vector<float> no8_ref(M_MAX * KF), a8_ref(M_MAX * RF), inj8_ref(M_MAX * HCF), x8_ref(M_MAX * DF);
                            for (uint32_t m = 0; m < M_MAX; ++m) {
                                for (uint32_t s = 0; s < HCF; ++s) {
                                    double sq = 0.0;
                                    for (uint32_t c = 0; c < DF; ++c) {
                                        const double v = double(h8p[m * KF + s * DF + c]);
                                        sq += v * v;
                                    }
                                    const double ri = 1.0 / std::sqrt(sq / double(DF) + double(eps));
                                    for (uint32_t c = 0; c < DF; ++c) {
                                        no8_ref[m * KF + s * DF + c] = float(double(h8p[m * KF + s * DF + c]) * ri * double(f32_from_bf16(wnf.w[s * DF + c])));
                                    }
                                }
                                for (uint32_t n = 0; n < RF; ++n) a8_ref[m * RF + n] = float(silu_d(wdnf.dot(no8_ref.data() + m * KF, n) / double(HCF)));
                                for (uint32_t s = 0; s < HCF; ++s) inj8_ref[m * HCF + s] = float(2.0 * sig_d(wdnf.dot(no8_ref.data() + m * KF, RF + s) / double(HCF)));
                                for (uint32_t d = 0; d < DF; ++d) {
                                    double sum = 0.0;
                                    for (uint32_t s = 0; s < HCF; ++s) sum += sig_d(wupf.dot(a8_ref.data() + m * RF, s * DF + d)) * double(no8_ref[m * KF + s * DF + d]);
                                    x8_ref[m * DF + d] = float(sum / double(HCF));
                                }
                            }
                            for (uint32_t m_arg : {5u, 8u}) {
                                for (bool comb : {true, false}) {
                                    const uint32_t N_cur = RF + (comb ? HCF : 0u);
                                    for (bool a16 : {false, true}) {
                                        id<MTLComputePipelineState> pd = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                                            dev, "test_tfc_g32_m31", hc_lib31, "tfc_hc_downv_bf16_m8_m31", u32_f,
                                            {{mi::fc::FC_ALIGNED16, a16}, {mi::fc::FC_ADD_RESIDUAL, comb}});
                                        id<MTLComputePipelineState> pu = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                                            dev, "test_tfc_g32_m31", hc_lib31, "tfc_hc_upv_bf16_m8_m31", u32_f,
                                            {{mi::fc::FC_ALIGNED16, a16}});
                                        EXPECT(pd != nil && pu != nil, "failed bf16 hc m31 m8 PSOs");
                                        std::memset([ba8 contents], 0, M_MAX * RF * 2u);
                                        std::memset([binj8 contents], 0, M_MAX * HCF * 4u);
                                        std::memset([bx8 contents], 0, M_MAX * DF * 2u);
                                        id<MTLCommandBuffer> cb = [q commandBuffer];
                                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                                        [enc setComputePipelineState:pd];
                                        [enc setBuffer:wdnf.bw offset:0 atIndex:0]; [enc setBuffer:bh8 offset:0 atIndex:1];
                                        [enc setBuffer:wnf.bw offset:0 atIndex:2]; [enc setBuffer:ba8 offset:0 atIndex:3];
                                        [enc setBuffer:binj8 offset:0 atIndex:4]; [enc setBuffer:brinv8 offset:0 atIndex:5];
                                        [enc setBytes:&m_arg length:4 atIndex:6]; [enc setBytes:&eps length:4 atIndex:7];
                                        [enc dispatchThreadgroups:MTLSizeMake((N_cur + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                                        [enc setComputePipelineState:pu];
                                        [enc setBuffer:wupf.bw offset:0 atIndex:0]; [enc setBuffer:ba8 offset:0 atIndex:1];
                                        [enc setBuffer:bh8 offset:0 atIndex:2]; [enc setBuffer:wnf.bw offset:0 atIndex:3];
                                        [enc setBuffer:brinv8 offset:0 atIndex:4]; [enc setBuffer:bx8 offset:0 atIndex:5];
                                        [enc setBytes:&m_arg length:4 atIndex:6];
                                        [enc dispatchThreadgroups:MTLSizeMake(DF / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(HCF * 32u, 1, 1)];
                                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                                        const uint16_t* ap = reinterpret_cast<const uint16_t*>([ba8 contents]);
                                        const float* ip = reinterpret_cast<const float*>([binj8 contents]);
                                        const __fp16* xp = reinterpret_cast<const __fp16*>([bx8 contents]);
                                        float mea = 0.0f, mei = 0.0f, mex = 0.0f;
                                        for (uint32_t i = 0; i < m_arg * RF; ++i) mea = std::max(mea, std::fabs(f32_from_bf16(ap[i]) - a8_ref[i]));
                                        if (comb) {
                                            for (uint32_t i = 0; i < m_arg * HCF; ++i) mei = std::max(mei, std::fabs(ip[i] - inj8_ref[i]));
                                        }
                                        for (uint32_t i = 0; i < m_arg * DF; ++i) mex = std::max(mex, std::fabs(float(xp[i]) - x8_ref[i]));
                                        EXPECT(mea < 1e-2f && mei < 1e-2f && mex < 1e-2f,
                                               "bf16_hc m31 m8(M=%u,comb=%d,a16=%d) err a=%.5f inj=%.5f x=%.5f",
                                               m_arg, comb ? 1 : 0, a16 ? 1 : 0, mea, mei, mex);
                                    }
                                }
                            }
                            // Q8_HC Affine uint8_g16 320B-superblock numerical parity: repack_q8_hc (including split w0+w1 row-concat),
                            // M=1 (tfc_hc_downv_q8_st_m1 + tfc_hc_upv_q8_fap_m1) and
                            // M={2,5,8} (tfc_hc_downv_q8_m8 + tfc_hc_upv_q8_m8) on both m30 and m31.
                            {
                                const size_t dn_q8_c_sz = mi::TileQ4Cache::tile_nbytes(NF, KF, mi::TileKind::Q8_HC);
                                const size_t dn_q8_f_sz = mi::TileQ4Cache::tile_nbytes(RF, KF, mi::TileKind::Q8_HC);
                                const size_t up_q8_sz = mi::TileQ4Cache::tile_nbytes(KF, RF, mi::TileKind::Q8_HC);
                                id<MTLBuffer> b_dn_q8_c = [dev newBufferWithLength:dn_q8_c_sz options:MTLResourceStorageModeShared];
                                id<MTLBuffer> b_dn_q8_f = [dev newBufferWithLength:dn_q8_f_sz options:MTLResourceStorageModeShared];
                                id<MTLBuffer> b_up_q8 = [dev newBufferWithLength:up_q8_sz options:MTLResourceStorageModeShared];
                                // Split wdnf into [RF, KF] + [HCF, KF] to also exercise row-concatenation path.
                                mi::TileQ4Cache::repack_q8_hc(
                                    reinterpret_cast<const uint8_t*>(wdnf.w.data()), RF,
                                    reinterpret_cast<const uint8_t*>(wdnf.w.data() + size_t(RF) * KF), HCF,
                                    KF, reinterpret_cast<uint8_t*>([b_dn_q8_c contents]));
                                mi::TileQ4Cache::repack_q8_hc(
                                    reinterpret_cast<const uint8_t*>(wdnf.w.data()), RF,
                                    nullptr, 0u,
                                    KF, reinterpret_cast<uint8_t*>([b_dn_q8_f contents]));
                                mi::TileQ4Cache::repack_q8_hc(
                                    reinterpret_cast<const uint8_t*>(wupf.w.data()), KF,
                                    nullptr, 0u,
                                    RF, reinterpret_cast<uint8_t*>([b_up_q8 contents]));
                                // Exact CPU dequantized dot product over 320B-superblock affine uint8_g16 bytes
                                auto q8_dot = [](const uint8_t* q8, uint32_t /*N_dim*/, uint32_t K_dim, const float* x, uint32_t row) -> double {
                                    const uint32_t n_sb = K_dim >> 8u;
                                    const uint8_t* row_p = q8 + static_cast<size_t>(row) * n_sb * 320ull;
                                    double acc = 0.0;
                                    for (uint32_t s = 0u; s < n_sb; ++s) {
                                        const uint8_t* blk = row_p + static_cast<size_t>(s) * 320ull;
                                        const __fp16* sb_blk = reinterpret_cast<const __fp16*>(blk + 256ull);
                                        for (uint32_t g = 0u; g < 16u; ++g) {
                                            const double sc = static_cast<double>(sb_blk[g * 2u + 0u]);
                                            const double bi = static_cast<double>(sb_blk[g * 2u + 1u]);
                                            for (uint32_t i = 0u; i < 16u; ++i) {
                                                acc += (static_cast<double>(blk[g * 16u + i]) * sc + bi) * static_cast<double>(x[s * 256u + g * 16u + i]);
                                            }
                                        }
                                    }
                                    return acc;
                                };
                                const uint8_t* dn_q8_p = reinterpret_cast<const uint8_t*>([b_dn_q8_c contents]);
                                const uint8_t* up_q8_p = reinterpret_cast<const uint8_t*>([b_up_q8 contents]);
                                std::vector<float> a1_q8(RF), inj1_q8(HCF), x1_q8(DF);
                                for (uint32_t n = 0u; n < RF; ++n) a1_q8[n] = float(silu_d(q8_dot(dn_q8_p, NF, KF, no_ref.data(), n) / double(HCF)));
                                for (uint32_t s = 0u; s < HCF; ++s) inj1_q8[s] = float(2.0 * sig_d(q8_dot(dn_q8_p, NF, KF, no_ref.data(), RF + s) / double(HCF)));
                                for (uint32_t d = 0u; d < DF; ++d) {
                                    double sum = 0.0;
                                    for (uint32_t s = 0u; s < HCF; ++s) sum += sig_d(q8_dot(up_q8_p, KF, RF, a1_q8.data(), s * DF + d)) * double(no_ref[s * DF + d]);
                                    x1_q8[d] = float(sum / double(HCF));
                                }
                                std::vector<float> a8_q8(M_MAX * RF), inj8_q8(M_MAX * HCF), x8_q8(M_MAX * DF);
                                for (uint32_t m = 0u; m < M_MAX; ++m) {
                                    for (uint32_t n = 0u; n < RF; ++n) a8_q8[m * RF + n] = float(silu_d(q8_dot(dn_q8_p, NF, KF, no8_ref.data() + m * KF, n) / double(HCF)));
                                    for (uint32_t s = 0u; s < HCF; ++s) inj8_q8[m * HCF + s] = float(2.0 * sig_d(q8_dot(dn_q8_p, NF, KF, no8_ref.data() + m * KF, RF + s) / double(HCF)));
                                    for (uint32_t d = 0u; d < DF; ++d) {
                                        double sum = 0.0;
                                        for (uint32_t s = 0u; s < HCF; ++s) sum += sig_d(q8_dot(up_q8_p, KF, RF, a8_q8.data() + m * RF, s * DF + d)) * double(no8_ref[m * KF + s * DF + d]);
                                        x8_q8[m * DF + d] = float(sum / double(HCF));
                                    }
                                }
                                // M=1 Q8 HC on both m30 and m31 libraries
                                for (int lib_i = 0; lib_i < 2; ++lib_i) {
                                    id<MTLLibrary> cur_lib = (lib_i == 0) ? hc_lib : hc_lib31;
                                    const char* cur_dom = (lib_i == 0) ? "test_tfc_q8_m30" : "test_tfc_q8_m31";
                                    for (bool comb : {true, false}) {
                                        const uint32_t N_cur = RF + (comb ? HCF : 0u);
                                        id<MTLBuffer> cur_dn = comb ? b_dn_q8_c : b_dn_q8_f;
                                        for (bool a16 : {false, true}) {
                                            id<MTLComputePipelineState> pd = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                                                dev, cur_dom, cur_lib, "tfc_hc_downv_q8_st_m1", u32_f,
                                                {{mi::fc::FC_ALIGNED16, a16}, {mi::fc::FC_ADD_RESIDUAL, comb}});
                                            id<MTLComputePipelineState> pu = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                                                dev, cur_dom, cur_lib, "tfc_hc_upv_q8_fap_m1", u32_f,
                                                {{mi::fc::FC_ADD_RESIDUAL, comb}});
                                            EXPECT(pd != nil && pu != nil, "failed q8 hc m1 PSOs (lib=%d)", lib_i);
                                            std::memset([binjf contents], 0, HCF * 4u);
                                            std::memset([bxf contents], 0, DF * 2u);
                                            id<MTLCommandBuffer> cb = [q commandBuffer];
                                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                                            [enc setComputePipelineState:pd];
                                            [enc setBuffer:cur_dn offset:0 atIndex:0]; [enc setBuffer:bhf offset:0 atIndex:1];
                                            [enc setBuffer:wnf.bw offset:0 atIndex:2]; [enc setBuffer:bapf offset:0 atIndex:3];
                                            [enc setBuffer:brinvf offset:0 atIndex:4]; [enc setBytes:&eps length:4 atIndex:5];
                                            [enc dispatchThreadgroups:MTLSizeMake((N_cur + 3u) / 4u, HCF, 1) threadsPerThreadgroup:MTLSizeMake((DF >= 2048u ? 4u : 2u) * 32u, 1, 1)];
                                            [enc setComputePipelineState:pu];
                                            [enc setBuffer:b_up_q8 offset:0 atIndex:0]; [enc setBuffer:bapf offset:0 atIndex:1];
                                            [enc setBuffer:bhf offset:0 atIndex:2]; [enc setBuffer:wnf.bw offset:0 atIndex:3];
                                            [enc setBuffer:brinvf offset:0 atIndex:4]; [enc setBuffer:bxf offset:0 atIndex:5];
                                            [enc setBuffer:binjf offset:0 atIndex:6];
                                            [enc dispatchThreadgroups:MTLSizeMake(DF / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                                            const float* ip = reinterpret_cast<const float*>([binjf contents]);
                                            const __fp16* xp = reinterpret_cast<const __fp16*>([bxf contents]);
                                            float mei_q8 = 0.0f, mex_q8 = 0.0f, mei_bf = 0.0f, mex_bf = 0.0f;
                                            if (comb) {
                                                for (uint32_t s = 0u; s < HCF; ++s) {
                                                    mei_q8 = std::max(mei_q8, std::fabs(ip[s] - inj1_q8[s]));
                                                    mei_bf = std::max(mei_bf, std::fabs(ip[s] - inj_ref[s]));
                                                }
                                            }
                                            for (uint32_t d = 0u; d < DF; ++d) {
                                                mex_q8 = std::max(mex_q8, std::fabs(float(xp[d]) - x1_q8[d]));
                                                mex_bf = std::max(mex_bf, std::fabs(float(xp[d]) - x_ref[d]));
                                            }
                                            EXPECT(mei_q8 < 2e-3f && mex_q8 < 2e-3f && mei_bf < 2e-2f && mex_bf < 2e-2f,
                                                   "q8_hc m1(lib=%d,comb=%d,a16=%d) vs_q8(inj=%.5f,x=%.5f) vs_bf16(inj=%.5f,x=%.5f)",
                                                   lib_i, comb ? 1 : 0, a16 ? 1 : 0, mei_q8, mex_q8, mei_bf, mex_bf);
                                        }
                                    }
                                }
                                // M={2, 5, 8} Q8 HC on both m30 and m31 libraries (2-dispatch down + up)
                                for (int lib_i = 0; lib_i < 2; ++lib_i) {
                                    id<MTLLibrary> cur_lib = (lib_i == 0) ? hc_lib : hc_lib31;
                                    const char* cur_dom = (lib_i == 0) ? "test_tfc_q8_m30" : "test_tfc_q8_m31";
                                    for (uint32_t m_arg : {2u, 5u, 8u}) {
                                        for (bool comb : {true, false}) {
                                            const uint32_t N_cur = RF + (comb ? HCF : 0u);
                                            id<MTLBuffer> cur_dn = comb ? b_dn_q8_c : b_dn_q8_f;
                                            for (bool a16 : {false, true}) {
                                                id<MTLComputePipelineState> pd = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                                                    dev, cur_dom, cur_lib, "tfc_hc_downv_q8_m8", u32_f,
                                                    {{mi::fc::FC_ALIGNED16, a16}, {mi::fc::FC_ADD_RESIDUAL, comb}});
                                                id<MTLComputePipelineState> pu = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                                                    dev, cur_dom, cur_lib, "tfc_hc_upv_q8_m8", u32_f, {});
                                                EXPECT(pd != nil && pu != nil, "failed q8 hc m8 PSOs (lib=%d)", lib_i);
                                                std::memset([ba8 contents], 0, M_MAX * RF * 2u);
                                                std::memset([binj8 contents], 0, M_MAX * HCF * 4u);
                                                std::memset([bx8 contents], 0, M_MAX * DF * 2u);
                                                id<MTLCommandBuffer> cb = [q commandBuffer];
                                                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                                                [enc setComputePipelineState:pd];
                                                [enc setBuffer:cur_dn offset:0 atIndex:0]; [enc setBuffer:bh8 offset:0 atIndex:1];
                                                [enc setBuffer:wnf.bw offset:0 atIndex:2]; [enc setBuffer:ba8 offset:0 atIndex:3];
                                                [enc setBuffer:binj8 offset:0 atIndex:4]; [enc setBuffer:brinv8 offset:0 atIndex:5];
                                                [enc setBytes:&m_arg length:4 atIndex:6]; [enc setBytes:&eps length:4 atIndex:7];
                                                [enc dispatchThreadgroups:MTLSizeMake((N_cur + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                                                [enc setComputePipelineState:pu];
                                                [enc setBuffer:b_up_q8 offset:0 atIndex:0]; [enc setBuffer:ba8 offset:0 atIndex:1];
                                                [enc setBuffer:bh8 offset:0 atIndex:2]; [enc setBuffer:wnf.bw offset:0 atIndex:3];
                                                [enc setBuffer:brinv8 offset:0 atIndex:4]; [enc setBuffer:bx8 offset:0 atIndex:5];
                                                [enc setBytes:&m_arg length:4 atIndex:6];
                                                [enc dispatchThreadgroups:MTLSizeMake(DF / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(HCF * 32u, 1, 1)];
                                                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                                                const __fp16* ap = reinterpret_cast<const __fp16*>([ba8 contents]);
                                                const float* ip = reinterpret_cast<const float*>([binj8 contents]);
                                                const __fp16* xp = reinterpret_cast<const __fp16*>([bx8 contents]);
                                                float mea_q8 = 0.0f, mei_q8 = 0.0f, mex_q8 = 0.0f, mei_bf = 0.0f, mex_bf = 0.0f;
                                                for (uint32_t i = 0u; i < m_arg * RF; ++i) mea_q8 = std::max(mea_q8, std::fabs(float(ap[i]) - a8_q8[i]));
                                                if (comb) {
                                                    for (uint32_t i = 0u; i < m_arg * HCF; ++i) {
                                                        mei_q8 = std::max(mei_q8, std::fabs(ip[i] - inj8_q8[i]));
                                                        mei_bf = std::max(mei_bf, std::fabs(ip[i] - inj8_ref[i]));
                                                    }
                                                }
                                                for (uint32_t i = 0u; i < m_arg * DF; ++i) {
                                                    mex_q8 = std::max(mex_q8, std::fabs(float(xp[i]) - x8_q8[i]));
                                                    mex_bf = std::max(mex_bf, std::fabs(float(xp[i]) - x8_ref[i]));
                                                }
                                                EXPECT(mea_q8 < 1e-2f && mei_q8 < 1e-2f && mex_q8 < 1e-2f && mei_bf < 2e-2f && mex_bf < 2e-2f,
                                                       "q8_hc m8(lib=%d,M=%u,comb=%d,a16=%d) vs_q8(a=%.5f,inj=%.5f,x=%.5f) vs_bf16(inj=%.5f,x=%.5f)",
                                                       lib_i, m_arg, comb ? 1 : 0, a16 ? 1 : 0, mea_q8, mei_q8, mex_q8, mei_bf, mex_bf);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                // M = 70 (tiled sk=1 and sk=2 + tfc_hc_reduce + tfc_hc_inj_bf16 + tfc_hc_up_bf16_t)
                for (uint32_t sk : {1u, 2u}) {
                    uint32_t m_arg = 70u;
                    id<MTLComputePipelineState> pinj = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                        dev, "test_tfc_g32", hc_lib, "tfc_hc_inj_bf16", u32_hc, {});
                    id<MTLComputePipelineState> pd = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                        dev, "test_tfc_g32", hc_lib, "tfc_hc_down_bf16_t", u32_hc, {});
                    id<MTLComputePipelineState> pred = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                        dev, "test_tfc_g32", hc_lib, "tfc_hc_reduce", {{mi::fc::FC_HC_BRANCHES, HC}, {mi::fc::FC_DIM_N, R}}, {});
                    id<MTLComputePipelineState> pu = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                        dev, "test_tfc_g32", hc_lib, "tfc_hc_up_bf16_t", u32_hc, {});
                    EXPECT(pinj != nil && pd != nil && pred != nil && pu != nil, "failed bf16 hc tiled PSOs");
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pinj];
                    [enc setBuffer:wdn.bw offset:0 atIndex:0]; [enc setBuffer:bno offset:0 atIndex:1];
                    [enc setBuffer:binj offset:0 atIndex:2]; [enc setBytes:&m_arg length:4 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(m_arg, HC, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:pd];
                    [enc setBuffer:wdn.bw offset:0 atIndex:0]; [enc setBuffer:bno offset:0 atIndex:1];
                    [enc setBuffer:ba offset:0 atIndex:2]; [enc setBytes:&m_arg length:4 atIndex:3];
                    [enc setBuffer:bp offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(R / 64u, (m_arg + 63u) / 64u, sk) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    if (sk > 1u) {
                        uint32_t msk[2] = {m_arg, sk};
                        [enc setComputePipelineState:pred];
                        [enc setBuffer:bp offset:0 atIndex:0]; [enc setBuffer:ba offset:0 atIndex:1];
                        [enc setBytes:msk length:sizeof(msk) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((m_arg * R + 31u) / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    [enc setComputePipelineState:pu];
                    [enc setBuffer:wup.bw offset:0 atIndex:0]; [enc setBuffer:ba offset:0 atIndex:1];
                    [enc setBuffer:bno offset:0 atIndex:2]; [enc setBuffer:bx offset:0 atIndex:3];
                    [enc setBytes:&m_arg length:4 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(D / (64u / HC), (m_arg + 63u) / 64u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    verify_hc(m_arg, sk == 1u ? "tiled_sk1" : "tiled_sk2");
                }
            }

            // 8d. Q8_g32 LM Head (M=1 GEMV1+argmax, M=5 MMA+argmax) + DFlash Q8_g32 Head (f16x + topk16_p1)
            {
                constexpr uint32_t N = 135u, K = 256u, M = 5u;
                Q8G32Mat mh = make_q8_g32(N, K);
                id<MTLBuffer> bx = [dev newBufferWithLength:M * K * 2u options:MTLResourceStorageModeShared];
                id<MTLBuffer> by = [dev newBufferWithLength:M * N * 4u options:MTLResourceStorageModeShared];
                struct ArgOut { uint32_t idx; float val; };
                const uint32_t ntg1 = (N + 7u) / 8u, ntg8 = (N + 31u) / 32u;
                id<MTLBuffer> bp = [dev newBufferWithLength:M * ntg1 * sizeof(ArgOut) options:MTLResourceStorageModeShared];
                __fp16* xp = reinterpret_cast<__fp16*>([bx contents]);
                std::vector<float> xf(M * K);
                for (uint32_t i = 0; i < M * K; ++i) { xp[i] = static_cast<__fp16>(-0.5f + ((next_u32() & 1023u) / 1023.0f)); xf[i] = float(xp[i]); }
                const std::vector<std::pair<uint32_t, uint32_t>> h_u32 = {
                    {mi::fc::FC_DIM_N, N}, {mi::fc::FC_DIM_K, K}, {mi::fc::FC_GROUP_SIZE, 32u}
                };
                // M=1 GEMV1 + argmax
                {
                    id<MTLComputePipelineState> p1 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                        dev, "test_tfc_g32", head_lib, "tfc_head_q8_gemv1_argmax", h_u32, {});
                    EXPECT(p1 != nil, "failed tfc_head_q8_gemv1_argmax");
                    QmmP qp{1u, N, K, 0u};
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:p1];
                    [enc setBuffer:mh.bw offset:0 atIndex:0]; [enc setBuffer:mh.bs offset:0 atIndex:1];
                    [enc setBuffer:mh.bb offset:0 atIndex:2]; [enc setBuffer:bx offset:0 atIndex:3];
                    [enc setBuffer:by offset:0 atIndex:4]; [enc setBuffer:bp offset:0 atIndex:5];
                    [enc setBytes:&qp length:sizeof(qp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(ntg1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    const float* yp = reinterpret_cast<const float*>([by contents]);
                    const ArgOut* pp = reinterpret_cast<const ArgOut*>([bp contents]);
                    float me = 0.0f;
                    for (uint32_t tg = 0; tg < ntg1; ++tg) {
                        float bv = -1e30f; uint32_t bi = 0;
                        for (uint32_t l = 0; l < 8u && tg * 8u + l < N; ++l) {
                            const uint32_t gn = tg * 8u + l;
                            me = std::max(me, std::fabs(yp[gn] - static_cast<float>(mh.dot(xf.data(), gn))));
                            if (yp[gn] > bv) { bv = yp[gn]; bi = gn; }
                        }
                        EXPECT(pp[tg].idx == bi && std::fabs(pp[tg].val - bv) < 1e-5f, "q8_gemv1 argmax mismatch tg=%u", tg);
                    }
                    EXPECT(me < 1e-2f, "q8_gemv1 max_err=%.5f", me);
                }
                // M=5 MMA + argmax
                {
                    id<MTLComputePipelineState> p8 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                        dev, "test_tfc_g32", head_lib, "tfc_head_q8_mma_max", h_u32, {{mi::fc::FC_ALIGNED16, true}});
                    EXPECT(p8 != nil, "failed tfc_head_q8_mma_max");
                    QmmP qp{M, N, K, 0u};
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:p8];
                    [enc setBuffer:mh.bw offset:0 atIndex:0]; [enc setBuffer:mh.bs offset:0 atIndex:1];
                    [enc setBuffer:mh.bb offset:0 atIndex:2]; [enc setBuffer:bx offset:0 atIndex:3];
                    [enc setBuffer:by offset:0 atIndex:4]; [enc setBuffer:bp offset:0 atIndex:5];
                    [enc setBytes:&qp length:sizeof(qp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(ntg8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    const float* yp = reinterpret_cast<const float*>([by contents]);
                    const ArgOut* pp = reinterpret_cast<const ArgOut*>([bp contents]);
                    float me = 0.0f;
                    for (uint32_t r = 0; r < M; ++r) {
                        for (uint32_t tg = 0; tg < ntg8; ++tg) {
                            float bv = -1e30f; uint32_t bi = 0;
                            for (uint32_t l = 0; l < 32u && tg * 32u + l < N; ++l) {
                                const uint32_t gn = tg * 32u + l;
                                me = std::max(me, std::fabs(yp[r * N + gn] - static_cast<float>(mh.dot(xf.data() + r * K, gn))));
                                if (yp[r * N + gn] > bv) { bv = yp[r * N + gn]; bi = gn; }
                            }
                            const ArgOut& ao = pp[r * ntg8 + tg];
                            EXPECT(ao.idx == bi && std::fabs(ao.val - bv) < 1e-5f, "q8_mma argmax mismatch r=%u tg=%u", r, tg);
                        }
                    }
                    EXPECT(me < 1e-2f, "q8_mma max_err=%.5f", me);
                }
                // DFlash dflash_lmhead_q8_f16x (M=5 with row_map)
                {
                    struct DfP { uint32_t M, N, K_in, use_row_map, vocab_size, pad; };
                    constexpr uint32_t V_SUB = 67u;
                    std::vector<uint32_t> rmap(V_SUB);
                    for (uint32_t i = 0; i < V_SUB; ++i) rmap[i] = (i * 2u) % N;
                    id<MTLBuffer> brm = [dev newBufferWithBytes:rmap.data() length:V_SUB * 4u options:MTLResourceStorageModeShared];
                    id<MTLComputePipelineState> pdf = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                        dev, "test_tfc_g32", df_lib, "dflash_lmhead_q8_f16x",
                        {{mi::fc::FC_DIM_K, K}, {mi::fc::FC_GROUP_SIZE, 32u}}, {{mi::fc::FC_ALIGNED16, true}});
                    EXPECT(pdf != nil, "failed dflash_lmhead_q8_f16x");
                    DfP dp{M, V_SUB, K, 1u, N, 1u};
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pdf];
                    [enc setBuffer:mh.bw offset:0 atIndex:0]; [enc setBuffer:mh.bs offset:0 atIndex:1];
                    [enc setBuffer:mh.bb offset:0 atIndex:2]; [enc setBuffer:bx offset:0 atIndex:3];
                    [enc setBuffer:brm offset:0 atIndex:4]; [enc setBuffer:by offset:0 atIndex:5];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((V_SUB + 31u) / 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    const float* yp = reinterpret_cast<const float*>([by contents]);
                    float me = 0.0f;
                    for (uint32_t r = 0; r < M; ++r)
                        for (uint32_t c = 0; c < V_SUB; ++c)
                            me = std::max(me, std::fabs(yp[r * V_SUB + c] - static_cast<float>(mh.dot(xf.data() + r * K, rmap[c]))));
                    EXPECT(me < 1e-2f, "dflash_lmhead_q8_f16x max_err=%.5f", me);
                }
            }

            // 8e. Q4_g32 MoE decode + prefill parity (tfc_q4d_moe_router1 vs tfc_q4d_moe_router_nb, tfc_moe_gu1, tfc_moe_dn1)
            {
                constexpr uint32_t D = 256u, I = 128u, E = 8u, KT = 2u, M = 5u;
                struct MoeRt { uint32_t M; };
                Bf16Mat wr = make_bf16(E, D, 0.1f);
                Q4G32Mat sw = make_q4_g32(1u, D);
                Q4G32Mat wsg = make_q4_g32(I, D), wsu = make_q4_g32(I, D), wsd = make_q4_g32(D, I);
                id<MTLBuffer> bx = [dev newBufferWithLength:M * D * 2u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bl = [dev newBufferWithLength:M * E * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bsg = [dev newBufferWithLength:M * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bmid = [dev newBufferWithLength:(M * KT + M) * I * 2u options:MTLResourceStorageModeShared];
                __fp16* xp = reinterpret_cast<__fp16*>([bx contents]);
                std::vector<float> xf(M * D);
                for (uint32_t i = 0; i < M * D; ++i) { xp[i] = static_cast<__fp16>(-0.5f + ((next_u32() & 1023u) / 1023.0f)); xf[i] = float(xp[i]); }
                const std::vector<std::pair<uint32_t, uint32_t>> moe_u32 = {
                    {mi::fc::FC_DIM_D, D}, {mi::fc::FC_NUM_EXPERTS, E}, {mi::fc::FC_TOP_K, KT},
                    {mi::fc::FC_DIM_INTER, I}, {mi::fc::FC_HC_BRANCHES, 4u}, {mi::fc::FC_GROUP_SIZE, 32u}
                };
                // router1 (M=1)
                {
                    id<MTLComputePipelineState> pr1 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                        dev, "test_tfc_g32", moe_lib, "tfc_q4d_moe_router1", moe_u32, {{mi::fc::FC_ALIGNED16, true}});
                    EXPECT(pr1 != nil, "failed g32 tfc_q4d_moe_router1");
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pr1];
                    [enc setBuffer:wr.bw offset:0 atIndex:0]; [enc setBuffer:bx offset:0 atIndex:1]; [enc setBuffer:bl offset:0 atIndex:2];
                    [enc setBuffer:sw.bw offset:0 atIndex:3]; [enc setBuffer:sw.bs offset:0 atIndex:4]; [enc setBuffer:sw.bb offset:0 atIndex:5];
                    [enc setBuffer:bsg offset:0 atIndex:6];
                    [enc setBuffer:wsg.bw offset:0 atIndex:8]; [enc setBuffer:wsg.bs offset:0 atIndex:9]; [enc setBuffer:wsg.bb offset:0 atIndex:10];
                    [enc setBuffer:wsu.bw offset:0 atIndex:11]; [enc setBuffer:wsu.bs offset:0 atIndex:12]; [enc setBuffer:wsu.bb offset:0 atIndex:13];
                    [enc setBuffer:bmid offset:0 atIndex:14];
                    [enc dispatchThreadgroups:MTLSizeMake(E / 4u + 1u + I / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    const float sg_gpu = *reinterpret_cast<const float*>([bsg contents]);
                    const float sg_ref = static_cast<float>(sig_d(sw.dot(xf.data(), 0)));
                    EXPECT(std::fabs(sg_gpu - sg_ref) < 1e-3f, "g32 router1 shared_gate err=%.5f", std::fabs(sg_gpu - sg_ref));
                    const __fp16* midp = reinterpret_cast<const __fp16*>([bmid contents]);
                    float me = 0.0f;
                    for (uint32_t c = 0; c < I; ++c) {
                        const double gv = wsg.dot(xf.data(), c), uv = wsu.dot(xf.data(), c);
                        me = std::max(me, std::fabs(float(midp[KT * I + c]) - static_cast<float>(silu_d(gv) * uv)));
                    }
                    EXPECT(me < 1e-2f, "g32 router1 shared_gu err=%.5f", me);
                }
                // router_nb (M=5)
                {
                    id<MTLComputePipelineState> prn = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                        dev, "test_tfc_g32", moe_lib, "tfc_q4d_moe_router_nb", moe_u32, {{mi::fc::FC_ALIGNED16, true}});
                    EXPECT(prn != nil, "failed g32 tfc_q4d_moe_router_nb");
                    MoeRt rt{M};
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:prn];
                    [enc setBuffer:wr.bw offset:0 atIndex:0]; [enc setBuffer:bx offset:0 atIndex:1]; [enc setBuffer:bl offset:0 atIndex:2];
                    [enc setBuffer:sw.bw offset:0 atIndex:3]; [enc setBuffer:sw.bs offset:0 atIndex:4]; [enc setBuffer:sw.bb offset:0 atIndex:5];
                    [enc setBuffer:bsg offset:0 atIndex:6]; [enc setBytes:&rt length:sizeof(rt) atIndex:7];
                    [enc setBuffer:wsg.bw offset:0 atIndex:8]; [enc setBuffer:wsg.bs offset:0 atIndex:9]; [enc setBuffer:wsg.bb offset:0 atIndex:10];
                    [enc setBuffer:wsu.bw offset:0 atIndex:11]; [enc setBuffer:wsu.bs offset:0 atIndex:12]; [enc setBuffer:wsu.bb offset:0 atIndex:13];
                    [enc setBuffer:bmid offset:0 atIndex:14];
                    [enc dispatchThreadgroups:MTLSizeMake(E / 8u + 1u + I / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    const float* sgp = reinterpret_cast<const float*>([bsg contents]);
                    const __fp16* midp = reinterpret_cast<const __fp16*>([bmid contents]);
                    float mesg = 0.0f, memid = 0.0f;
                    for (uint32_t r = 0; r < M; ++r) {
                        mesg = std::max(mesg, std::fabs(sgp[r] - static_cast<float>(sig_d(sw.dot(xf.data() + r * D, 0)))));
                        for (uint32_t c = 0; c < I; ++c) {
                            const double gv = wsg.dot(xf.data() + r * D, c), uv = wsu.dot(xf.data() + r * D, c);
                            memid = std::max(memid, std::fabs(float(midp[(M * KT + r) * I + c]) - static_cast<float>(silu_d(gv) * uv)));
                        }
                    }
                    EXPECT(mesg < 1e-3f && memid < 2e-2f, "g32 router_nb err sg=%.5f mid=%.5f", mesg, memid);
                }
                (void)wsd;
            }

            // 8f. BitScreenHead Q8_g32 and Q4_g32 end-to-end build + screen + rescore + argmax/topk parity
            {
                mi::MetalContext bs_ctx;
                constexpr uint32_t V = 4096u, D = 256u, P = 3u, TOPK = 8u;
                // Generate random query vectors X[P, D]
                id<MTLBuffer> bx = [dev newBufferWithLength:P * D * 2u options:MTLResourceStorageModeShared];
                __fp16* xp = reinterpret_cast<__fp16*>([bx contents]);
                std::vector<float> xf(P * D);
                for (uint32_t i = 0; i < P * D; ++i) {
                    xp[i] = static_cast<__fp16>(-1.0f + 2.0f * ((next_u32() & 1023u) / 1023.0f));
                    xf[i] = float(xp[i]);
                }
                // Helper: verify BitScreenHead (argmax + topk + exact rescored logits) for Q8_g32 and Q4_g32.
                // Plant TOPK strong signal rows aligned with each query row so top-1 and top-K are strongly separated.
                auto run_bs_test = [&](uint32_t bits) {
                    const uint32_t G = D / 32u;
                    const uint32_t w_per_row = (bits == 8u) ? (D / 4u) : (D / 8u);
                    std::vector<uint32_t> W(V * w_per_row, 0u);
                    std::vector<uint16_t> S(V * G), B(V * G);
                    std::vector<float> Wf(V * D);
                    auto quant_row = [&](uint32_t r, const float* row_f) {
                        std::fill(W.begin() + size_t(r) * w_per_row, W.begin() + size_t(r + 1u) * w_per_row, 0u);
                        const float qmax = (bits == 8u) ? 255.0f : 15.0f;
                        for (uint32_t g = 0; g < G; ++g) {
                            float mn = row_f[g * 32u], mx = mn;
                            for (uint32_t j = 1; j < 32u; ++j) {
                                mn = std::min(mn, row_f[g * 32u + j]);
                                mx = std::max(mx, row_f[g * 32u + j]);
                            }
                            float sc = (mx > mn) ? ((mx - mn) / qmax) : 1e-4f;
                            const uint16_t su = bf16_from_f32(sc), bu = bf16_from_f32(mn);
                            S[r * G + g] = su; B[r * G + g] = bu;
                            const float scq = f32_from_bf16(su), biq = f32_from_bf16(bu);
                            for (uint32_t j = 0; j < 32u; ++j) {
                                const uint32_t qv = static_cast<uint32_t>(std::clamp(
                                    std::lround((row_f[g * 32u + j] - biq) / std::max(scq, 1e-8f)), 0l, long(qmax)));
                                const uint32_t idx = g * 32u + j;
                                if (bits == 8u) {
                                    W[r * w_per_row + (idx >> 2u)] |= (qv << (8u * (idx & 3u)));
                                } else {
                                    W[r * w_per_row + (idx >> 3u)] |= (qv << (4u * (idx & 7u)));
                                }
                                Wf[r * D + idx] = scq * float(qv) + biq;
                            }
                        }
                    };
                    std::vector<float> tmp(D);
                    for (uint32_t r = 0; r < V; ++r) {
                        for (uint32_t c = 0; c < D; ++c)
                            tmp[c] = (-0.5f + ((next_u32() & 255u) / 255.0f)) * 0.25f;
                        quant_row(r, tmp.data());
                    }
                    // Plant distinct top-K signal rows for each of the P query rows
                    for (uint32_t p_i = 0; p_i < P; ++p_i) {
                        for (uint32_t k = 0; k < TOPK; ++k) {
                            const uint32_t target_row = 100u + p_i * 517u + k * 23u;
                            const float amp = 2.5f - 0.15f * float(k);
                            for (uint32_t c = 0; c < D; ++c) tmp[c] = amp * xf[p_i * D + c];
                            quant_row(target_row, tmp.data());
                        }
                    }
                    id<MTLBuffer> bw = [dev newBufferWithBytes:W.data() length:W.size() * 4u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bs = [dev newBufferWithBytes:S.data() length:S.size() * 2u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bb = [dev newBufferWithBytes:B.data() length:B.size() * 2u options:MTLResourceStorageModeShared];

                    mi::spec::BitScreenHead head;
                    mi::spec::BitScreenHead::InitOptions bso{};
                    bso.hidden_size = D;
                    bso.bs_vocab    = V;
                    bso.bs_small    = 0u;
                    bso.max_batch_p = P;
                    bso.weight_bits = bits;
                    bso.group_size  = 32u;
                    bso.need_argmax = true;
                    bso.need_topk   = true;
                    bso.shared_rescore_out = true;
                    head.init(bs_ctx, bw, 0u, bs, 0u, bb, 0u, bso);
                    EXPECT(head.ready(), "BitScreenHead Q%u_g32 failed init", bits);

                    id<MTLBuffer> barg = [dev newBufferWithLength:P * 4u options:MTLResourceStorageModeShared];
                    struct TopkCand { float val; uint32_t id; };
                    id<MTLBuffer> btk  = [dev newBufferWithLength:P * TOPK * sizeof(TopkCand) options:MTLResourceStorageModeShared];

                    // 1. encode_argmax (B=1)
                    {
                        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)bs_ctx.new_command_buffer();
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        head.encode_argmax(enc, bx, bw, 0u, bs, 0u, bb, 0u, 1u, false, 0u, barg);
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        // CPU exact reference for row 0
                        float best_v = -1e30f; uint32_t best_i = 0u;
                        for (uint32_t r = 0; r < V; ++r) {
                            double acc = 0.0;
                            for (uint32_t c = 0; c < D; ++c) acc += double(Wf[r * D + c]) * double(xf[c]);
                            if (float(acc) > best_v) { best_v = float(acc); best_i = r; }
                        }
                        const uint32_t got_i = *reinterpret_cast<const uint32_t*>([barg contents]);
                        EXPECT(got_i == best_i, "BitScreen Q%u_g32 argmax mismatch got=%u ref=%u", bits, got_i, best_i);
                    }
                    // 2. encode_topk (P=3, TOPK=8)
                    {
                        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)bs_ctx.new_command_buffer();
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        head.encode_topk(enc, bx, bw, 0u, bs, 0u, bb, 0u, P, false, 0u, TOPK, btk);
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        const TopkCand* got = reinterpret_cast<const TopkCand*>([btk contents]);
                        for (uint32_t p_i = 0; p_i < P; ++p_i) {
                            std::vector<std::pair<float, uint32_t>> ref(V);
                            for (uint32_t r = 0; r < V; ++r) {
                                double acc = 0.0;
                                for (uint32_t c = 0; c < D; ++c) acc += double(Wf[r * D + c]) * double(xf[p_i * D + c]);
                                ref[r] = {float(acc), r};
                            }
                            std::partial_sort(ref.begin(), ref.begin() + TOPK, ref.end(),
                                              [](const auto& a, const auto& b) {
                                                  return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                                              });
                            float max_err = 0.0f;
                            for (uint32_t k = 0; k < TOPK; ++k) {
                                const TopkCand& c = got[p_i * TOPK + k];
                                EXPECT(c.id == ref[k].second, "BitScreen Q%u_g32 p=%u k=%u id=%u ref=%u",
                                       bits, p_i, k, c.id, ref[k].second);
                                max_err = std::max(max_err, std::fabs(c.val - ref[k].first));
                            }
                            EXPECT(max_err < 2e-2f, "BitScreen Q%u_g32 p=%u rescore max_err=%.5f", bits, p_i, max_err);
                        }
                    }
                };
                run_bs_test(8u);
                run_bs_test(4u);
            }
            std::printf("test_tfc_shaders: Q4_g32 + BF16/Q8_HC + Q8_g32 LM Head / BitScreen / DFlash GPU vs CPU parity OK\n");
        }

        // 9. Qwen4 Tile320 (Q4_g32) repack + seg4_t320_m8_tn2/tn4 + out_inj_t320_m8_tn1 + tuned MoE (fused top-K) GPU vs CPU parity.
        if (q4dec_lib != nil) {
            uint64_t st = 0x320CAFE123456789ull;
            auto next_u32 = [&]() -> uint32_t {
                st = st * 6364136223846793005ull + 1442695040888963407ull;
                return static_cast<uint32_t>(st >> 32u);
            };
            auto bf16_from_f32 = [](float v) -> uint16_t {
                uint32_t u = 0; std::memcpy(&u, &v, 4);
                return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
            };
            struct Q4T320Mat {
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
                    const uint32_t KW = K / 8u, G32 = K / 32u;
                    double acc = 0.0;
                    for (uint32_t g = 0; g < G32; ++g) {
                        const double sc = bf16f(s[row * G32 + g]);
                        const double bi = bf16f(b[row * G32 + g]);
                        for (uint32_t wi = 0; wi < 4u; ++wi) {
                            const uint32_t wd = w[row * KW + g * 4u + wi];
                            for (uint32_t nib = 0; nib < 8u; ++nib) {
                                acc += (static_cast<double>((wd >> (4u * nib)) & 0xFu) * sc + bi) *
                                       static_cast<double>(x[g * 32u + wi * 8u + nib]);
                            }
                        }
                    }
                    return acc;
                }
            };
            auto make_t320 = [&](uint32_t N, uint32_t K) {
                Q4T320Mat m{N, K, std::vector<uint32_t>(N * (K / 8u)), std::vector<uint16_t>(N * (K / 32u)), std::vector<uint16_t>(N * (K / 32u)), nil};
                for (auto& wd : m.w) wd = next_u32();
                for (size_t i = 0; i < m.s.size(); ++i) {
                    m.s[i] = bf16_from_f32(0.01f + 0.03f * ((next_u32() & 255u) / 255.0f));
                    m.b[i] = bf16_from_f32(-0.15f + 0.30f * ((next_u32() & 255u) / 255.0f));
                }
                const size_t sz = mi::TileQ4Cache::tile_nbytes(N, K, mi::TileKind::TILE320);
                m.tile = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
                mi::TileQ4Cache::repack_tile320(reinterpret_cast<const uint8_t*>(m.w.data()),
                                                reinterpret_cast<const uint8_t*>(m.s.data()),
                                                reinterpret_cast<const uint8_t*>(m.b.data()),
                                                N, K, reinterpret_cast<uint8_t*>([m.tile contents]));
                return m;
            };
            id<MTLCommandQueue> q = [dev newCommandQueue];
            struct QmmP { uint32_t M, N, K, add_res; };

            // 9a. seg4_t320_m8_tn2 & seg4_t320_m8_tn4 across M in {3, 5, 8}
            {
                constexpr uint32_t K = 512u, N0 = 64u, N1 = 64u, N2 = 32u, N3 = 32u, MAXM = 8u;
                Q4T320Mat m0 = make_t320(N0, K), m1 = make_t320(N1, K), m2 = make_t320(N2, K), m3 = make_t320(N3, K);
                id<MTLBuffer> bx = [dev newBufferWithLength:MAXM * K * 2u options:MTLResourceStorageModeShared];
                __fp16* xp = reinterpret_cast<__fp16*>([bx contents]);
                std::vector<float> xf(MAXM * K);
                for (uint32_t i = 0; i < MAXM * K; ++i) { xp[i] = static_cast<__fp16>(-0.5f + ((next_u32() & 1023u) / 1023.0f)); xf[i] = float(xp[i]); }
                id<MTLBuffer> by0 = [dev newBufferWithLength:MAXM * N0 * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> by1 = [dev newBufferWithLength:MAXM * N1 * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> by2 = [dev newBufferWithLength:MAXM * N2 * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> by3 = [dev newBufferWithLength:MAXM * N3 * 4u options:MTLResourceStorageModeShared];
                const std::vector<std::pair<uint32_t, uint32_t>> seg_u32 = {
                    {mi::fc::FC_DIM_K, K}, {mi::fc::FC_SEG_N0, N0}, {mi::fc::FC_SEG_N1, N1},
                    {mi::fc::FC_SEG_N2, N2}, {mi::fc::FC_SEG_N3, N3}
                };
                const char* fns[2] = {"tfc_q4d_seg4_t320_m8_tn2", "tfc_q4d_seg4_t320_m8_tn4"};
                const uint32_t bns[2] = {16u, 32u};
                const uint32_t ms[3] = {3u, 5u, 8u};
                for (int fi = 0; fi < 2; ++fi) {
                    id<MTLComputePipelineState> pso = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                        dev, "test_tfc_t320", q4dec_lib, fns[fi], seg_u32, {});
                    EXPECT(pso != nil, "failed %s", fns[fi]);
                    for (uint32_t M : ms) {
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
                        [enc dispatchThreadgroups:MTLSizeMake((N0 + N1 + N2 + N3) / bns[fi], 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        auto chk = [&](const Q4T320Mat& mat, id<MTLBuffer> buf, const char* tag) {
                            const float* yp = reinterpret_cast<const float*>([buf contents]);
                            float me = 0.0f;
                            for (uint32_t r = 0; r < M; ++r)
                                for (uint32_t c = 0; c < mat.N; ++c)
                                    me = std::max(me, std::fabs(yp[r * mat.N + c] - static_cast<float>(mat.dot(xf.data() + r * K, c))));
                            EXPECT(me < 1e-2f, "%s M=%u %s max_err=%.5f", fns[fi], M, tag, me);
                        };
                        chk(m0, by0, "seg0"); chk(m1, by1, "seg1"); chk(m2, by2, "seg2"); chk(m3, by3, "seg3");
                    }
                }
            }

            // 9b. out_inj_t320_m8_tn1 across M in {3, 5, 8}
            {
                constexpr uint32_t N = 64u, K = 512u, HC = 4u, MAXM = 8u;
                Q4T320Mat mw = make_t320(N, K);
                id<MTLBuffer> bx = [dev newBufferWithLength:MAXM * K * 2u options:MTLResourceStorageModeShared];
                id<MTLBuffer> by = [dev newBufferWithLength:MAXM * N * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bh = [dev newBufferWithLength:MAXM * HC * N * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bi = [dev newBufferWithLength:MAXM * HC * 4u options:MTLResourceStorageModeShared];
                __fp16* xp = reinterpret_cast<__fp16*>([bx contents]);
                std::vector<float> xf(MAXM * K), h0(MAXM * HC * N), inj(MAXM * HC);
                for (uint32_t i = 0; i < MAXM * K; ++i) { xp[i] = static_cast<__fp16>(-0.5f + ((next_u32() & 1023u) / 1023.0f)); xf[i] = float(xp[i]); }
                for (uint32_t i = 0; i < MAXM * HC * N; ++i) h0[i] = -1.0f + 2.0f * ((next_u32() & 1023u) / 1023.0f);
                for (uint32_t i = 0; i < MAXM * HC; ++i) inj[i] = 0.2f + 1.5f * ((next_u32() & 1023u) / 1023.0f);
                std::memcpy([bi contents], inj.data(), inj.size() * 4u);
                const std::vector<std::pair<uint32_t, uint32_t>> out_u32 = {
                    {mi::fc::FC_DIM_N, N}, {mi::fc::FC_DIM_K, K}, {mi::fc::FC_HC_BRANCHES, HC}
                };
                id<MTLComputePipelineState> pso = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                    dev, "test_tfc_t320", q4dec_lib, "tfc_q4d_out_inj_t320_m8_tn1", out_u32, {});
                EXPECT(pso != nil, "failed tfc_q4d_out_inj_t320_m8_tn1");
                for (uint32_t M : {3u, 5u, 8u}) {
                    std::memcpy([bh contents], h0.data(), h0.size() * 4u);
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
                    EXPECT(mey < 1e-2f && meh < 2e-2f, "out_inj_t320_m8_tn1 M=%u err y=%.5f h=%.5f", M, mey, meh);
                }
            }

            // 9c. Fused top-K MoE gate/up (tfc_q4d_moe_gu_topk_r1_nsg4) + tuned M=5 gate/up & down (Q4_g32) parity
            if (moe_lib != nil) {
                constexpr uint32_t D = 1024u, E = 64u, KT = 8u, I = 512u, HC = 4u, M5 = 5u;
                const uint32_t KW_G = D / 8u, G_G = D / 32u, KW_D = I / 8u, G_D = I / 32u;
                auto silu_d = [](double x) { return (x > -80.0) ? (x / (1.0 + std::exp(-x))) : 0.0; };
                struct Q4Exp {
                    uint32_t E_n, O, K_n;
                    std::vector<uint32_t> w; std::vector<uint16_t> s, b;
                    id<MTLBuffer> bw = nil, bs = nil, bb = nil;
                    double dot(uint32_t e, const float* x, uint32_t row) const {
                        const uint32_t kw = K_n / 8u, g32 = K_n / 32u;
                        const size_t r0 = size_t(e) * O + row;
                        double acc = 0.0;
                        for (uint32_t g = 0; g < g32; ++g) {
                            const double sc = Q4T320Mat::bf16f(s[r0 * g32 + g]);
                            const double bi = Q4T320Mat::bf16f(b[r0 * g32 + g]);
                            for (uint32_t wi = 0; wi < 4u; ++wi) {
                                const uint32_t wd = w[r0 * kw + g * 4u + wi];
                                for (uint32_t nb = 0; nb < 8u; ++nb)
                                    acc += (double((wd >> (4u * nb)) & 0xFu) * sc + bi) * double(x[g * 32u + wi * 8u + nb]);
                            }
                        }
                        return acc;
                    }
                };
                auto make_exp = [&](uint32_t en, uint32_t o, uint32_t kn) {
                    Q4Exp m{en, o, kn, std::vector<uint32_t>(size_t(en) * o * (kn / 8u)),
                            std::vector<uint16_t>(size_t(en) * o * (kn / 32u)),
                            std::vector<uint16_t>(size_t(en) * o * (kn / 32u)), nil, nil, nil};
                    for (auto& wd : m.w) wd = next_u32();
                    for (size_t i = 0; i < m.s.size(); ++i) {
                        m.s[i] = bf16_from_f32(0.008f + 0.016f * ((next_u32() & 255u) / 255.0f));
                        m.b[i] = bf16_from_f32(-0.08f + 0.16f * ((next_u32() & 255u) / 255.0f));
                    }
                    m.bw = [dev newBufferWithBytes:m.w.data() length:m.w.size() * 4u options:MTLResourceStorageModeShared];
                    m.bs = [dev newBufferWithBytes:m.s.data() length:m.s.size() * 2u options:MTLResourceStorageModeShared];
                    m.bb = [dev newBufferWithBytes:m.b.data() length:m.b.size() * 2u options:MTLResourceStorageModeShared];
                    return m;
                };
                Q4Exp wg = make_exp(E, I, D), wu = make_exp(E, I, D);
                Q4Exp wd = make_exp(E, D, I), wsd = make_exp(1u, D, I);
                id<MTLBuffer> bx = [dev newBufferWithLength:M5 * D * 2u options:MTLResourceStorageModeShared];
                __fp16* xp = reinterpret_cast<__fp16*>([bx contents]);
                std::vector<float> xf(M5 * D);
                for (uint32_t i = 0; i < M5 * D; ++i) { xp[i] = static_cast<__fp16>(-0.4f + 0.8f * ((next_u32() & 1023u) / 1023.0f)); xf[i] = float(xp[i]); }
                id<MTLBuffer> bl = [dev newBufferWithLength:M5 * E * 4u options:MTLResourceStorageModeShared];
                float* lp = reinterpret_cast<float*>([bl contents]);
                for (uint32_t i = 0; i < M5 * E; ++i) lp[i] = -3.0f + 6.0f * ((next_u32() & 4095u) / 4095.0f);
                id<MTLBuffer> bidx = [dev newBufferWithLength:M5 * KT * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bwt  = [dev newBufferWithLength:M5 * KT * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bsg  = [dev newBufferWithLength:M5 * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bmid = [dev newBufferWithLength:M5 * (KT + 1u) * I * 2u options:MTLResourceStorageModeShared];
                id<MTLBuffer> by   = [dev newBufferWithLength:M5 * D * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bh   = [dev newBufferWithLength:M5 * HC * D * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> binj = [dev newBufferWithLength:M5 * HC * 4u options:MTLResourceStorageModeShared];
                std::vector<float> sgt(M5), h0(M5 * HC * D), inj(M5 * HC);
                for (uint32_t i = 0; i < M5; ++i) sgt[i] = 0.25f + 0.5f * ((next_u32() & 255u) / 255.0f);
                for (uint32_t i = 0; i < M5 * HC * D; ++i) h0[i] = -0.5f + ((next_u32() & 1023u) / 1023.0f);
                for (uint32_t i = 0; i < M5 * HC; ++i) inj[i] = 0.2f + 1.2f * ((next_u32() & 255u) / 255.0f);
                std::memcpy([bsg contents], sgt.data(), sgt.size() * 4u);
                std::memcpy([binj contents], inj.data(), inj.size() * 4u);
                // Seed shared-expert mid rows so down kernel tests both routed and shared experts.
                __fp16* midp = reinterpret_cast<__fp16*>([bmid contents]);
                for (uint32_t i = 0; i < M5 * (KT + 1u) * I; ++i) midp[i] = static_cast<__fp16>(-0.3f + 0.6f * ((next_u32() & 511u) / 511.0f));
                const std::vector<std::pair<uint32_t, uint32_t>> moe_u32 = {
                    {mi::fc::FC_DIM_D, D}, {mi::fc::FC_NUM_EXPERTS, E}, {mi::fc::FC_TOP_K, KT},
                    {mi::fc::FC_DIM_INTER, I}, {mi::fc::FC_GROUP_SIZE, 32u}
                };
                std::vector<std::pair<uint32_t, uint32_t>> moe_dn_u32 = moe_u32;
                moe_dn_u32.emplace_back(mi::fc::FC_HC_BRANCHES, HC);
                id<MTLComputePipelineState> p_gu1 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                    dev, "test_tfc_t320", moe_lib, "tfc_q4d_moe_gu_topk_r1_nsg4", moe_u32, {{mi::fc::FC_ALIGNED16, true}});
                id<MTLComputePipelineState> p_dn1 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                    dev, "test_tfc_t320", moe_lib, "tfc_q4d_moe_dn_np1_nsg2", moe_dn_u32, {{mi::fc::FC_ALIGNED16, true}});
                id<MTLComputePipelineState> p_gu8 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                    dev, "test_tfc_t320", moe_lib, "tfc_q4d_moe_gu_r2_nsg4", moe_u32, {{mi::fc::FC_ALIGNED16, true}});
                id<MTLComputePipelineState> p_dn8 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                    dev, "test_tfc_t320", moe_lib, "tfc_q4d_moe_dn_np2_nsg4", moe_dn_u32, {{mi::fc::FC_ALIGNED16, true}});
                EXPECT(p_gu1 != nil && p_dn1 != nil && p_gu8 != nil && p_dn8 != nil, "failed tuned MoE decode pipelines");

                // CPU reference top-K for all M5 rows (descending value, ascending expert id tie-break, stored ascending id)
                std::vector<uint32_t> ref_idx(M5 * KT);
                std::vector<float> ref_wt(M5 * KT);
                for (uint32_t r = 0; r < M5; ++r) {
                    std::vector<std::pair<float, uint32_t>> sc(E);
                    for (uint32_t e = 0; e < E; ++e) sc[e] = {lp[r * E + e], e};
                    std::partial_sort(sc.begin(), sc.begin() + KT, sc.end(), [](const auto& a, const auto& b) {
                        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                    });
                    const float mv = sc[0].first;
                    std::sort(sc.begin(), sc.begin() + KT, [](const auto& a, const auto& b) { return a.second < b.second; });
                    double tot = 0.0;
                    for (uint32_t k = 0; k < KT; ++k) tot += std::exp(double(sc[k].first - mv));
                    for (uint32_t k = 0; k < KT; ++k) {
                        ref_idx[r * KT + k] = sc[k].second;
                        ref_wt[r * KT + k] = static_cast<float>(std::exp(double(sc[k].first - mv)) / tot);
                    }
                }
                struct MoeRt { uint32_t M; };

                // Test M=1 fused top-K gate/up + down
                {
                    std::memcpy([bh contents], h0.data(), h0.size() * 4u);
                    MoeRt rt{1u};
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:p_gu1];
                    [enc setBuffer:wg.bw offset:0 atIndex:0]; [enc setBuffer:wg.bs offset:0 atIndex:1]; [enc setBuffer:wg.bb offset:0 atIndex:2];
                    [enc setBuffer:wu.bw offset:0 atIndex:3]; [enc setBuffer:wu.bs offset:0 atIndex:4]; [enc setBuffer:wu.bb offset:0 atIndex:5];
                    [enc setBuffer:bx offset:0 atIndex:6]; [enc setBuffer:bl offset:0 atIndex:7]; [enc setBuffer:bmid offset:0 atIndex:8];
                    [enc setBytes:&rt length:sizeof(rt) atIndex:9];
                    [enc setBuffer:bidx offset:0 atIndex:10]; [enc setBuffer:bwt offset:0 atIndex:11];
                    [enc dispatchThreadgroups:MTLSizeMake(I / 4u, KT, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:p_dn1];
                    [enc setBuffer:wd.bw offset:0 atIndex:0]; [enc setBuffer:wd.bs offset:0 atIndex:1]; [enc setBuffer:wd.bb offset:0 atIndex:2];
                    [enc setBuffer:wsd.bw offset:0 atIndex:3]; [enc setBuffer:wsd.bs offset:0 atIndex:4]; [enc setBuffer:wsd.bb offset:0 atIndex:5];
                    [enc setBuffer:bmid offset:0 atIndex:6]; [enc setBuffer:bidx offset:0 atIndex:7]; [enc setBuffer:bwt offset:0 atIndex:8];
                    [enc setBuffer:bsg offset:0 atIndex:9]; [enc setBuffer:by offset:0 atIndex:10];
                    [enc setBytes:&rt length:sizeof(rt) atIndex:11];
                    [enc setBuffer:bh offset:0 atIndex:12]; [enc setBuffer:binj offset:0 atIndex:13];
                    [enc dispatchThreadgroups:MTLSizeMake(D / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                    const uint32_t* ip = reinterpret_cast<const uint32_t*>([bidx contents]);
                    const float* wp = reinterpret_cast<const float*>([bwt contents]);
                    float me_wt = 0.0f, me_mid = 0.0f, me_y = 0.0f, me_h = 0.0f;
                    for (uint32_t k = 0; k < KT; ++k) {
                        EXPECT(ip[k] == ref_idx[k], "gu_topk M=1 idx[%u]=%u ref=%u", k, ip[k], ref_idx[k]);
                        me_wt = std::max(me_wt, std::fabs(wp[k] - ref_wt[k]));
                        for (uint32_t o = 0; o < I; ++o) {
                            const double gv = wg.dot(ref_idx[k], xf.data(), o), uv = wu.dot(ref_idx[k], xf.data(), o);
                            me_mid = std::max(me_mid, std::fabs(float(midp[k * I + o]) - static_cast<float>(silu_d(gv) * uv)));
                        }
                    }
                    std::vector<float> midf((KT + 1u) * I);
                    for (uint32_t i = 0; i < (KT + 1u) * I; ++i) midf[i] = float(midp[i]);
                    const float* yp = reinterpret_cast<const float*>([by contents]);
                    const float* hp = reinterpret_cast<const float*>([bh contents]);
                    for (uint32_t o = 0; o < D; ++o) {
                        double acc = double(sgt[0]) * wsd.dot(0u, midf.data() + KT * I, o);
                        for (uint32_t k = 0; k < KT; ++k) acc += double(ref_wt[k]) * wd.dot(ref_idx[k], midf.data() + k * I, o);
                        me_y = std::max(me_y, std::fabs(yp[o] - float(acc)));
                        for (uint32_t s = 0; s < HC; ++s)
                            me_h = std::max(me_h, std::fabs(hp[s * D + o] - (h0[s * D + o] + float(acc) * inj[s])));
                    }
                    EXPECT(me_wt < 1e-6f && me_mid < 2e-2f && me_y < 2e-2f && me_h < 2e-2f,
                           "MoE M=1 fused topk+dn err wt=%.7f mid=%.5f y=%.5f h=%.5f", me_wt, me_mid, me_y, me_h);
                }

                // Test M=5 tuned gu_r2_nsg4 + dn_np2_nsg4
                {
                    std::memcpy([bidx contents], ref_idx.data(), ref_idx.size() * 4u);
                    std::memcpy([bwt contents], ref_wt.data(), ref_wt.size() * 4u);
                    std::memcpy([bh contents], h0.data(), h0.size() * 4u);
                    MoeRt rt{M5};
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:p_gu8];
                    [enc setBuffer:wg.bw offset:0 atIndex:0]; [enc setBuffer:wg.bs offset:0 atIndex:1]; [enc setBuffer:wg.bb offset:0 atIndex:2];
                    [enc setBuffer:wu.bw offset:0 atIndex:3]; [enc setBuffer:wu.bs offset:0 atIndex:4]; [enc setBuffer:wu.bb offset:0 atIndex:5];
                    [enc setBuffer:bx offset:0 atIndex:6]; [enc setBuffer:bidx offset:0 atIndex:7]; [enc setBuffer:bmid offset:0 atIndex:8];
                    [enc setBytes:&rt length:sizeof(rt) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(I / 8u, M5 * KT, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:p_dn8];
                    [enc setBuffer:wd.bw offset:0 atIndex:0]; [enc setBuffer:wd.bs offset:0 atIndex:1]; [enc setBuffer:wd.bb offset:0 atIndex:2];
                    [enc setBuffer:wsd.bw offset:0 atIndex:3]; [enc setBuffer:wsd.bs offset:0 atIndex:4]; [enc setBuffer:wsd.bb offset:0 atIndex:5];
                    [enc setBuffer:bmid offset:0 atIndex:6]; [enc setBuffer:bidx offset:0 atIndex:7]; [enc setBuffer:bwt offset:0 atIndex:8];
                    [enc setBuffer:bsg offset:0 atIndex:9]; [enc setBuffer:by offset:0 atIndex:10];
                    [enc setBytes:&rt length:sizeof(rt) atIndex:11];
                    [enc setBuffer:bh offset:0 atIndex:12]; [enc setBuffer:binj offset:0 atIndex:13];
                    [enc dispatchThreadgroups:MTLSizeMake(D / 16u, M5, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                    float me_mid = 0.0f, me_y = 0.0f, me_h = 0.0f;
                    for (uint32_t r = 0; r < M5; ++r) {
                        for (uint32_t k = 0; k < KT; ++k) {
                            const uint32_t slot = r * KT + k;
                            for (uint32_t o = 0; o < I; ++o) {
                                const double gv = wg.dot(ref_idx[slot], xf.data() + r * D, o);
                                const double uv = wu.dot(ref_idx[slot], xf.data() + r * D, o);
                                me_mid = std::max(me_mid, std::fabs(float(midp[slot * I + o]) - static_cast<float>(silu_d(gv) * uv)));
                            }
                        }
                    }
                    std::vector<float> midf(M5 * (KT + 1u) * I);
                    for (size_t i = 0; i < midf.size(); ++i) midf[i] = float(midp[i]);
                    const float* yp = reinterpret_cast<const float*>([by contents]);
                    const float* hp = reinterpret_cast<const float*>([bh contents]);
                    for (uint32_t r = 0; r < M5; ++r) {
                        for (uint32_t o = 0; o < D; ++o) {
                            double acc = double(sgt[r]) * wsd.dot(0u, midf.data() + (M5 * KT + r) * I, o);
                            for (uint32_t k = 0; k < KT; ++k)
                                acc += double(ref_wt[r * KT + k]) * wd.dot(ref_idx[r * KT + k], midf.data() + (r * KT + k) * I, o);
                            me_y = std::max(me_y, std::fabs(yp[r * D + o] - float(acc)));
                            for (uint32_t s = 0; s < HC; ++s) {
                                const size_t ho = (size_t(r) * HC + s) * D + o;
                                me_h = std::max(me_h, std::fabs(hp[ho] - (h0[ho] + float(acc) * inj[r * HC + s])));
                            }
                        }
                    }
                    EXPECT(me_mid < 2e-2f && me_y < 2e-2f && me_h < 2e-2f,
                           "MoE M=5 gu_r2_nsg4+dn_np2_nsg4 err mid=%.5f y=%.5f h=%.5f", me_mid, me_y, me_h);
                }
                (void)KW_G; (void)G_G; (void)KW_D; (void)G_D;
            }
            std::printf("test_tfc_shaders: Qwen4 Tile320 + tuned MoE (fused top-K) GPU vs CPU parity OK\n");
        }

        // 10. Wave 2 DFlash 2 parity: 4-SG register-resident BQ=32 dflash_attn_p1 (+ dflash_attn_p2)
        //     and register-uint2 lane-distributed tfc_bs_score_p7_nsg2 (D=2048, KW=64, NB=7).
        if (df_lib != nil && head_lib != nil) {
            uint64_t st = 0xDF2026B175C00111ull;
            auto next_u32 = [&]() -> uint32_t {
                st = st * 6364136223846793005ull + 1442695040888963407ull;
                return static_cast<uint32_t>(st >> 32u);
            };
            auto rand_f = [&](float lo, float hi) -> float {
                return lo + (hi - lo) * (static_cast<float>(next_u32() & 0xFFFFu) / 65535.0f);
            };
            id<MTLCommandQueue> q = [dev newCommandQueue];

            // 10a. dflash_attn_p1 (BQ=32) + dflash_attn_p2 across B in {5, 8}, CAUSAL in {0, 1}, num_splits in {1, 4}
            {
                constexpr uint32_t HQ = 16u, HKV = 2u, GQA = HQ / HKV, DH = 128u, WIN = 64u, MAX_B = 8u;
                constexpr uint32_t KV_LEN = 85u, Q_START = 85u, SINK = 12u, MAX_SPL = 4u;
                struct DfAttnParams {
                    uint32_t Q_batch, kv_len, q_start_pos, num_splits;
                    float scale_log2;
                    uint32_t window_size, sink_tokens, ring_capacity, mask_mode, mask_base_pos, min_q_pos, max_q_pos;
                    uint32_t use_page_table, num_active_pages, page_table_stride, num_q_heads, num_kv_heads;
                    uint32_t head_dim, flags, pad0;
                };
                const size_t q_cnt = size_t(HQ) * 8u * DH;
                const size_t ring_cnt = size_t(HKV) * WIN * DH;
                const size_t ext_cnt = size_t(HKV) * MAX_B * DH;
                id<MTLBuffer> bq = [dev newBufferWithLength:q_cnt * 2u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bkr = [dev newBufferWithLength:ring_cnt * 2u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bvr = [dev newBufferWithLength:ring_cnt * 2u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bke = [dev newBufferWithLength:ext_cnt * 2u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bve = [dev newBufferWithLength:ext_cnt * 2u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bout = [dev newBufferWithLength:size_t(MAX_B) * HQ * DH * 2u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bpo = [dev newBufferWithLength:size_t(MAX_B) * HQ * MAX_SPL * DH * 2u options:MTLResourceStorageModeShared];
                id<MTLBuffer> blse = [dev newBufferWithLength:size_t(MAX_B) * HQ * MAX_SPL * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bdum = [dev newBufferWithLength:256u options:MTLResourceStorageModeShared];
                auto fill_h = [&](id<MTLBuffer> buf, size_t n, float scale) {
                    __fp16* p = reinterpret_cast<__fp16*>([buf contents]);
                    std::vector<float> f(n);
                    for (size_t i = 0; i < n; ++i) { p[i] = static_cast<__fp16>(rand_f(-scale, scale)); f[i] = float(p[i]); }
                    return f;
                };
                const std::vector<float> qf = fill_h(bq, q_cnt, 0.5f);
                const std::vector<float> krf = fill_h(bkr, ring_cnt, 0.5f);
                const std::vector<float> vrf = fill_h(bvr, ring_cnt, 0.5f);
                const std::vector<float> kef = fill_h(bke, ext_cnt, 0.5f);
                const std::vector<float> vef = fill_h(bve, ext_cnt, 0.5f);
                const double scale_nat = 1.0 / std::sqrt(static_cast<double>(DH));
                const float scale_log2 = static_cast<float>(scale_nat * 1.4426950408889634);

                for (uint32_t causal : {0u, 1u}) {
                    const std::vector<std::pair<uint32_t, uint32_t>> fc_u32 = {
                        {mi::fc::FC_NUM_Q_HEADS, HQ}, {mi::fc::FC_NUM_KV_HEADS, HKV},
                        {mi::fc::FC_HEAD_DIM, DH}, {mi::fc::FC_RING_WINDOW, WIN},
                        {mi::fc::FC_MASK_MODE, causal}
                    };
                    id<MTLComputePipelineState> p1 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                        dev, "test_df_w2", df_lib, "dflash_attn_p1", fc_u32, {});
                    id<MTLComputePipelineState> p2 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                        dev, "test_df_w2", df_lib, "dflash_attn_p2", fc_u32, {});
                    EXPECT(p1 != nil && p2 != nil, "failed dflash_attn_p1/p2 causal=%u", causal);

                    for (uint32_t B : {5u, 8u}) {
                        const uint32_t n_qtiles = (B * GQA + 31u) / 32u;
                        for (uint32_t nspl : {1u, 4u}) {
                            DfAttnParams up{};
                            up.Q_batch = B; up.kv_len = KV_LEN; up.q_start_pos = Q_START; up.num_splits = nspl;
                            up.scale_log2 = scale_log2; up.window_size = WIN; up.sink_tokens = SINK; up.ring_capacity = WIN;
                            up.mask_mode = 2u; up.mask_base_pos = Q_START; up.min_q_pos = Q_START; up.max_q_pos = Q_START + B - 1u;
                            up.num_q_heads = HQ; up.num_kv_heads = HKV; up.head_dim = DH; up.flags = 0u;
                            id<MTLCommandBuffer> cb = [q commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            [enc setComputePipelineState:p1];
                            [enc setBuffer:bq offset:0 atIndex:0]; [enc setBuffer:bkr offset:0 atIndex:1];
                            [enc setBuffer:bvr offset:0 atIndex:2];
                            [enc setBuffer:(nspl == 1u ? bout : bpo) offset:0 atIndex:6];
                            [enc setBuffer:(nspl == 1u ? bdum : blse) offset:0 atIndex:7];
                            [enc setBytes:&up length:sizeof(up) atIndex:8];
                            [enc setBuffer:bke offset:0 atIndex:12]; [enc setBuffer:bve offset:0 atIndex:13];
                            [enc dispatchThreadgroups:MTLSizeMake(n_qtiles, HKV, nspl) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            if (nspl > 1u) {
                                [enc setComputePipelineState:p2];
                                [enc setBuffer:bpo offset:0 atIndex:0]; [enc setBuffer:blse offset:0 atIndex:1];
                                [enc setBuffer:bdum offset:0 atIndex:2]; [enc setBuffer:bout offset:0 atIndex:3];
                                [enc setBytes:&up length:sizeof(up) atIndex:4];
                                [enc dispatchThreadgroups:MTLSizeMake(HQ, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            }
                            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                            const __fp16* got = reinterpret_cast<const __fp16*>([bout contents]);
                            const uint32_t ring_k_begin = std::max((Q_START + 1u > WIN) ? (Q_START + 1u - WIN) : 0u, SINK);
                            const uint32_t n_ring = (KV_LEN > ring_k_begin) ? (KV_LEN - ring_k_begin) : 0u;
                            const uint32_t total_kv = n_ring + B;
                            float max_err = 0.0f;
                            for (uint32_t qt = 0; qt < B; ++qt) {
                                const uint32_t qp = Q_START + qt;
                                const uint32_t q_min = std::max((qp + 1u > WIN) ? (qp + 1u - WIN) : 0u, SINK);
                                for (uint32_t hq = 0; hq < HQ; ++hq) {
                                    const uint32_t kvh = hq / GQA;
                                    const float* qv = qf.data() + (size_t(hq) * 8u + qt) * DH;
                                    std::vector<double> sc(total_kv, -1e300);
                                    double mx = -1e300;
                                    for (uint32_t j = 0; j < total_kv; ++j) {
                                        bool valid = false;
                                        const float* kv = nullptr;
                                        if (j < n_ring) {
                                            const uint32_t pos = ring_k_begin + j;
                                            valid = (pos >= q_min);
                                            kv = krf.data() + (size_t(kvh) * WIN + (pos % WIN)) * DH;
                                        } else {
                                            const uint32_t et = j - n_ring;
                                            valid = (causal == 0u) || (et <= qt);
                                            kv = kef.data() + (size_t(kvh) * B + et) * DH;
                                        }
                                        if (valid) {
                                            double dot = 0.0;
                                            for (uint32_t d = 0; d < DH; ++d) dot += double(qv[d]) * double(kv[d]);
                                            sc[j] = dot * scale_nat;
                                            mx = std::max(mx, sc[j]);
                                        }
                                    }
                                    double denom = 0.0;
                                    std::vector<double> out(DH, 0.0);
                                    for (uint32_t j = 0; j < total_kv; ++j) {
                                        if (sc[j] <= -1e200) continue;
                                        const double w = std::exp(sc[j] - mx);
                                        denom += w;
                                        const float* vv = (j < n_ring)
                                            ? (vrf.data() + (size_t(kvh) * WIN + ((ring_k_begin + j) % WIN)) * DH)
                                            : (vef.data() + (size_t(kvh) * B + (j - n_ring)) * DH);
                                        for (uint32_t d = 0; d < DH; ++d) out[d] += w * double(vv[d]);
                                    }
                                    for (uint32_t d = 0; d < DH; ++d) {
                                        const float ref = static_cast<float>(out[d] / denom);
                                        const float gv = float(got[(size_t(qt) * HQ + hq) * DH + d]);
                                        max_err = std::max(max_err, std::fabs(gv - ref));
                                    }
                                }
                            }
                            EXPECT(max_err < 3e-3f, "dflash_attn_p1 causal=%u B=%u spl=%u max_err=%.6f", causal, B, nspl, max_err);
                        }
                    }
                }
            }

            // 10b. tfc_bs_score_p7_nsg2 (D=2048, KW=64, NB=7 register-uint2 lane-distributed fast path)
            {
                constexpr uint32_t V = 8192u, D = 2048u, KW = D / 32u, P = 7u;
                struct BsParams { uint32_t V, B, n_extra, rows_per_sg; };
                struct ArgOut { uint32_t idx; float val; };
                std::vector<uint32_t> wb(size_t(V) * KW);
                std::vector<float> wm(size_t(V) * 2u);
                std::vector<uint32_t> xbp(size_t(P) * 3u * KW);
                std::vector<float> xpc(P, 0.0f);
                for (auto& u : wb) u = next_u32();
                for (uint32_t r = 0; r < V; ++r) { wm[r * 2u] = rand_f(-0.5f, 0.5f); wm[r * 2u + 1u] = rand_f(0.01f, 0.25f); }
                for (uint32_t b = 0; b < P; ++b) {
                    uint32_t tot = 0u;
                    for (uint32_t w = 0; w < KW; ++w) {
                        const uint32_t b0 = next_u32(), b1 = next_u32(), b2 = next_u32();
                        xbp[b * 3u * KW + w] = b0;
                        xbp[b * 3u * KW + KW + w] = b1;
                        xbp[b * 3u * KW + 2u * KW + w] = b2;
                        tot += static_cast<uint32_t>(__builtin_popcount(b0))
                             + (static_cast<uint32_t>(__builtin_popcount(b1)) << 1u)
                             + (static_cast<uint32_t>(__builtin_popcount(b2)) << 2u);
                    }
                    xpc[b] = static_cast<float>(tot);
                }
                id<MTLBuffer> bwb = [dev newBufferWithBytes:wb.data() length:wb.size() * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bwm = [dev newBufferWithBytes:wm.data() length:wm.size() * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bxb = [dev newBufferWithBytes:xbp.data() length:xbp.size() * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bxp = [dev newBufferWithBytes:xpc.data() length:xpc.size() * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bt2 = [dev newBufferWithLength:size_t(P) * 4096u * sizeof(ArgOut) options:MTLResourceStorageModeShared];
                id<MTLComputePipelineState> pbs = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                    dev, "test_df_w2", head_lib, "tfc_bs_score_p7_nsg2", {{mi::fc::FC_DIM_D, D}}, {});
                EXPECT(pbs != nil, "failed tfc_bs_score_p7_nsg2");
                const BsParams bp{V, P, 0u, V >> 11u};
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pbs];
                [enc setBuffer:bwb offset:0 atIndex:0]; [enc setBuffer:bwm offset:0 atIndex:1];
                [enc setBuffer:bxb offset:0 atIndex:2]; [enc setBuffer:bxp offset:0 atIndex:3];
                [enc setBuffer:bt2 offset:0 atIndex:4]; [enc setBytes:&bp length:sizeof(bp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(512u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                const ArgOut* got = reinterpret_cast<const ArgOut*>([bt2 contents]);
                float max_err = 0.0f;
                for (uint32_t s = 0; s < 2048u; ++s) {
                    const uint32_t slot0 = s * bp.rows_per_sg;
                    for (uint32_t b = 0; b < P; ++b) {
                        float v0 = -INFINITY, v1 = -INFINITY;
                        uint32_t i0 = 0u, i1 = 0u;
                        for (uint32_t rr = 0; rr < bp.rows_per_sg; ++rr) {
                            const uint32_t slot = slot0 + rr;
                            const uint32_t orig_row = rr * 2048u + s;
                            uint32_t dsum = 0u;
                            for (uint32_t w = 0; w < KW; ++w) {
                                const uint32_t ww = wb[size_t(slot) * KW + w];
                                dsum += static_cast<uint32_t>(__builtin_popcount(ww & xbp[b * 3u * KW + w]))
                                      + (static_cast<uint32_t>(__builtin_popcount(ww & xbp[b * 3u * KW + KW + w])) << 1u)
                                      + (static_cast<uint32_t>(__builtin_popcount(ww & xbp[b * 3u * KW + 2u * KW + w])) << 2u);
                            }
                            const float sc = (2.0f * float(dsum) - xpc[b] + wm[slot * 2u + 1u]) * wm[slot * 2u];
                            if (sc > v0) { v1 = v0; i1 = i0; v0 = sc; i0 = orig_row; }
                            else if (sc > v1) { v1 = sc; i1 = orig_row; }
                        }
                        const ArgOut g0 = got[size_t(b) * 4096u + 2u * s];
                        const ArgOut g1 = got[size_t(b) * 4096u + 2u * s + 1u];
                        EXPECT(g0.idx == i0 && g1.idx == i1,
                               "tfc_bs_score_p7_nsg2 s=%u b=%u idx=(%u,%u) ref=(%u,%u)", s, b, g0.idx, g1.idx, i0, i1);
                        max_err = std::max({max_err, std::fabs(g0.val - v0), std::fabs(g1.val - v1)});
                    }
                }
                EXPECT(max_err < 1e-3f, "tfc_bs_score_p7_nsg2 max_err=%.6f", max_err);
            }
            std::printf("test_tfc_shaders: Wave 2 DFlash 2 (dflash_attn_p1 BQ=32 + tfc_bs_score_p7_nsg2) parity OK\n");
        }

        // 11. M=12, 16 Fused Verify Kernels GPU vs CPU FP64 parity across all 5 Qwen4 subsystems:
        //     Tile320 seg4/out_inj, Metal 3.1 BF16 HC downv/upv, Q8_g32 & Q4_g64 head_mma16,
        //     and MoE router_nb_m16 + grouped BM=4 (sort4 + guv_bm4 + dnv_bm4 + reduce_inj) for g32 & g64.
        if (q4dec_lib != nil && head_lib != nil && hc_lib != nil && moe_lib != nil) {
            uint64_t st = 0x1616ABCD55AA9901ull;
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
            auto silu_d = [](double x) { return (x > -80.0) ? (x / (1.0 + std::exp(-x))) : 0.0; };
            auto sig_d  = [](double x) { return (x <= -80.0) ? 0.0 : ((x >= 80.0) ? 1.0 : 1.0 / (1.0 + std::exp(-x))); };
            id<MTLCommandQueue> q = [dev newCommandQueue];
            struct QmmP { uint32_t M, N, K, add_res; };

            // 11a & 11b: Tile320 seg4_t320_m16_tn2 + out_inj_t320_m16_tn1 at M=12, 16
            {
                struct T320M {
                    uint32_t N, K;
                    std::vector<uint32_t> w; std::vector<uint16_t> s, b;
                    id<MTLBuffer> tile = nil;
                    double dot(const float* x, uint32_t row) const {
                        const uint32_t KW = K / 8u, G32 = K / 32u;
                        double acc = 0.0;
                        for (uint32_t g = 0; g < G32; ++g) {
                            uint32_t su = uint32_t(s[row * G32 + g]) << 16u, bu = uint32_t(b[row * G32 + g]) << 16u;
                            float sc = 0.0f, bi = 0.0f; std::memcpy(&sc, &su, 4); std::memcpy(&bi, &bu, 4);
                            for (uint32_t wi = 0; wi < 4u; ++wi) {
                                const uint32_t wd = w[row * KW + g * 4u + wi];
                                for (uint32_t nb = 0; nb < 8u; ++nb)
                                    acc += (double((wd >> (4u * nb)) & 0xFu) * double(sc) + double(bi)) * double(x[g * 32u + wi * 8u + nb]);
                            }
                        }
                        return acc;
                    }
                };
                auto mk_t320 = [&](uint32_t N, uint32_t K) {
                    T320M m{N, K, std::vector<uint32_t>(N * (K / 8u)), std::vector<uint16_t>(N * (K / 32u)), std::vector<uint16_t>(N * (K / 32u)), nil};
                    for (auto& wd : m.w) wd = next_u32();
                    for (size_t i = 0; i < m.s.size(); ++i) {
                        m.s[i] = bf16_from_f32(0.01f + 0.025f * ((next_u32() & 255u) / 255.0f));
                        m.b[i] = bf16_from_f32(-0.15f + 0.30f * ((next_u32() & 255u) / 255.0f));
                    }
                    const size_t sz = mi::TileQ4Cache::tile_nbytes(N, K, mi::TileKind::TILE320);
                    m.tile = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
                    mi::TileQ4Cache::repack_tile320(reinterpret_cast<const uint8_t*>(m.w.data()),
                                                    reinterpret_cast<const uint8_t*>(m.s.data()),
                                                    reinterpret_cast<const uint8_t*>(m.b.data()),
                                                    N, K, reinterpret_cast<uint8_t*>([m.tile contents]));
                    return m;
                };
                constexpr uint32_t K = 512u, N0 = 64u, N1 = 64u, N2 = 32u, N3 = 32u, MAXM = 16u, HC = 4u;
                T320M m0 = mk_t320(N0, K), m1 = mk_t320(N1, K), m2 = mk_t320(N2, K), m3 = mk_t320(N3, K);
                id<MTLBuffer> bx  = [dev newBufferWithLength:MAXM * K * 2u options:MTLResourceStorageModeShared];
                id<MTLBuffer> by0 = [dev newBufferWithLength:MAXM * N0 * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> by1 = [dev newBufferWithLength:MAXM * N1 * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> by2 = [dev newBufferWithLength:MAXM * N2 * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> by3 = [dev newBufferWithLength:MAXM * N3 * 4u options:MTLResourceStorageModeShared];
                __fp16* xp = reinterpret_cast<__fp16*>([bx contents]);
                std::vector<float> xf(MAXM * K);
                for (uint32_t i = 0; i < MAXM * K; ++i) { xp[i] = static_cast<__fp16>(-0.5f + ((next_u32() & 1023u) / 1023.0f)); xf[i] = float(xp[i]); }
                id<MTLComputePipelineState> p_seg16 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                    dev, "test_tfc_m16", q4dec_lib, "tfc_q4d_seg4_t320_m16_tn2",
                    {{mi::fc::FC_DIM_K, K}, {mi::fc::FC_SEG_N0, N0}, {mi::fc::FC_SEG_N1, N1},
                     {mi::fc::FC_SEG_N2, N2}, {mi::fc::FC_SEG_N3, N3}}, {});
                EXPECT(p_seg16 != nil, "failed tfc_q4d_seg4_t320_m16_tn2");
                for (uint32_t M : {12u, 16u}) {
                    QmmP qp{M, N0 + N1 + N2 + N3, K, 0u};
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:p_seg16];
                    [enc setBuffer:m0.tile offset:0 atIndex:0]; [enc setBuffer:m1.tile offset:0 atIndex:1];
                    [enc setBuffer:m2.tile offset:0 atIndex:2]; [enc setBuffer:m3.tile offset:0 atIndex:3];
                    [enc setBuffer:bx offset:0 atIndex:4];
                    [enc setBuffer:by0 offset:0 atIndex:5]; [enc setBuffer:by1 offset:0 atIndex:6];
                    [enc setBuffer:by2 offset:0 atIndex:7]; [enc setBuffer:by3 offset:0 atIndex:8];
                    [enc setBytes:&qp length:sizeof(qp) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake((N0 + N1 + N2 + N3) / 16u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    auto chk = [&](const T320M& mat, id<MTLBuffer> buf, const char* tag) {
                        const float* yp = reinterpret_cast<const float*>([buf contents]);
                        float me = 0.0f;
                        for (uint32_t r = 0; r < M; ++r)
                            for (uint32_t c = 0; c < mat.N; ++c)
                                me = std::max(me, std::fabs(yp[r * mat.N + c] - static_cast<float>(mat.dot(xf.data() + r * K, c))));
                        EXPECT(me < 1.5e-2f, "seg4_t320_m16 M=%u %s max_err=%.5f", M, tag, me);
                    };
                    chk(m0, by0, "seg0"); chk(m1, by1, "seg1"); chk(m2, by2, "seg2"); chk(m3, by3, "seg3");
                }

                // 11b: out_inj_t320_m16_tn1
                id<MTLBuffer> bh  = [dev newBufferWithLength:MAXM * HC * N0 * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bin = [dev newBufferWithLength:MAXM * HC * 4u options:MTLResourceStorageModeShared];
                std::vector<float> h0(MAXM * HC * N0), inj(MAXM * HC);
                for (auto& v : h0) v = -1.0f + 2.0f * ((next_u32() & 1023u) / 1023.0f);
                for (auto& v : inj) v = 0.2f + 1.5f * ((next_u32() & 1023u) / 1023.0f);
                std::memcpy([bin contents], inj.data(), inj.size() * 4u);
                id<MTLComputePipelineState> p_out16 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                    dev, "test_tfc_m16", q4dec_lib, "tfc_q4d_out_inj_t320_m16_tn1",
                    {{mi::fc::FC_DIM_N, N0}, {mi::fc::FC_DIM_K, K}, {mi::fc::FC_HC_BRANCHES, HC}}, {});
                EXPECT(p_out16 != nil, "failed tfc_q4d_out_inj_t320_m16_tn1");
                for (uint32_t M : {12u, 16u}) {
                    std::memcpy([bh contents], h0.data(), h0.size() * 4u);
                    QmmP qp{M, N0, K, 0u};
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:p_out16];
                    [enc setBuffer:m0.tile offset:0 atIndex:0]; [enc setBuffer:bx offset:0 atIndex:1];
                    [enc setBuffer:by0 offset:0 atIndex:2]; [enc setBuffer:bh offset:0 atIndex:3];
                    [enc setBuffer:bin offset:0 atIndex:4]; [enc setBytes:&qp length:sizeof(qp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(N0 / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    const float* yp = reinterpret_cast<const float*>([by0 contents]);
                    const float* hp = reinterpret_cast<const float*>([bh contents]);
                    float mey = 0.0f, meh = 0.0f;
                    for (uint32_t r = 0; r < M; ++r)
                        for (uint32_t c = 0; c < N0; ++c) {
                            const float ref = static_cast<float>(m0.dot(xf.data() + r * K, c));
                            mey = std::max(mey, std::fabs(yp[r * N0 + c] - ref));
                            for (uint32_t s = 0; s < HC; ++s) {
                                const size_t ho = (size_t(r) * HC + s) * N0 + c;
                                meh = std::max(meh, std::fabs(hp[ho] - (h0[ho] + ref * inj[r * HC + s])));
                            }
                        }
                    EXPECT(mey < 1.5e-2f && meh < 2.5e-2f, "out_inj_t320_m16 M=%u err y=%.5f h=%.5f", M, mey, meh);
                }
            }

            // 11c: Apple9 Metal 3.1 BF16 HC m16 (downv + upv) at M=12, 16
            if (@available(macOS 14.0, *)) {
                if ([dev supportsFamily:MTLGPUFamilyApple9]) {
                    id<MTLLibrary> hc_lib31 = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, "tfc_hc_ple_m31.metallib");
                    EXPECT(hc_lib31 != nil, "failed tfc_hc_ple_m31.metallib for m16");
                    constexpr uint32_t DF = 1024u, HCF = 4u, RF = 256u, KF = HCF * DF, NF = RF + HCF, M_MAX = 16u;
                    const float eps = 1e-6f;
                    auto mk_bf16 = [&](uint32_t N, uint32_t K, float sc) {
                        std::vector<uint16_t> w(size_t(N) * K);
                        for (auto& v : w) v = bf16_from_f32(sc * (-1.0f + 2.0f * ((next_u32() & 1023u) / 1023.0f)));
                        id<MTLBuffer> b = [dev newBufferWithBytes:w.data() length:w.size() * 2u options:MTLResourceStorageModeShared];
                        return std::make_pair(std::move(w), b);
                    };
                    auto [wdn_w, wdn_b] = mk_bf16(NF, KF, 0.05f);
                    auto [wup_w, wup_b] = mk_bf16(KF, RF, 0.10f);
                    auto [wn_w,  wn_b]  = mk_bf16(1u, KF, 1.00f);
                    auto bf_dot = [&](const std::vector<uint16_t>& w, uint32_t K, const float* x, uint32_t row) {
                        double acc = 0.0;
                        for (uint32_t k = 0; k < K; ++k) acc += double(f32_from_bf16(w[size_t(row) * K + k])) * double(x[k]);
                        return acc;
                    };
                    id<MTLBuffer> bh16    = [dev newBufferWithLength:M_MAX * KF * 4u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> ba16    = [dev newBufferWithLength:M_MAX * RF * 2u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> brinv16 = [dev newBufferWithLength:M_MAX * HCF * 4u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> binj16  = [dev newBufferWithLength:M_MAX * HCF * 4u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bx16    = [dev newBufferWithLength:M_MAX * DF * 2u options:MTLResourceStorageModeShared];
                    float* hp = reinterpret_cast<float*>([bh16 contents]);
                    for (uint32_t i = 0; i < M_MAX * KF; ++i) hp[i] = -1.0f + 2.0f * ((next_u32() & 1023u) / 1023.0f);
                    std::vector<float> no_ref(M_MAX * KF), a_ref(M_MAX * RF), inj_ref(M_MAX * HCF), x_ref(M_MAX * DF);
                    for (uint32_t m = 0; m < M_MAX; ++m) {
                        for (uint32_t s = 0; s < HCF; ++s) {
                            double sq = 0.0;
                            for (uint32_t c = 0; c < DF; ++c) sq += double(hp[m * KF + s * DF + c]) * double(hp[m * KF + s * DF + c]);
                            const double ri = 1.0 / std::sqrt(sq / double(DF) + double(eps));
                            for (uint32_t c = 0; c < DF; ++c)
                                no_ref[m * KF + s * DF + c] = float(double(hp[m * KF + s * DF + c]) * ri * double(f32_from_bf16(wn_w[s * DF + c])));
                        }
                        for (uint32_t n = 0; n < RF; ++n) a_ref[m * RF + n] = float(silu_d(bf_dot(wdn_w, KF, no_ref.data() + m * KF, n) / double(HCF)));
                        for (uint32_t s = 0; s < HCF; ++s) inj_ref[m * HCF + s] = float(2.0 * sig_d(bf_dot(wdn_w, KF, no_ref.data() + m * KF, RF + s) / double(HCF)));
                        for (uint32_t d = 0; d < DF; ++d) {
                            double sum = 0.0;
                            for (uint32_t s = 0; s < HCF; ++s) sum += sig_d(bf_dot(wup_w, RF, a_ref.data() + m * RF, s * DF + d)) * double(no_ref[m * KF + s * DF + d]);
                            x_ref[m * DF + d] = float(sum / double(HCF));
                        }
                    }
                    const std::vector<std::pair<uint32_t, uint32_t>> u32_f = {
                        {mi::fc::FC_DIM_D, DF}, {mi::fc::FC_HC_BRANCHES, HCF}, {mi::fc::FC_DIM_N, RF}
                    };
                    for (uint32_t m_arg : {12u, 16u}) {
                        for (bool comb : {true, false}) {
                            const uint32_t N_cur = RF + (comb ? HCF : 0u);
                            for (bool a16 : {false, true}) {
                                id<MTLComputePipelineState> pd = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                                    dev, "test_tfc_m16", hc_lib31, "tfc_hc_downv_bf16_m16_m31", u32_f,
                                    {{mi::fc::FC_ALIGNED16, a16}, {mi::fc::FC_ADD_RESIDUAL, comb}});
                                id<MTLComputePipelineState> pu = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                                    dev, "test_tfc_m16", hc_lib31, "tfc_hc_upv_bf16_m16_m31", u32_f,
                                    {{mi::fc::FC_ALIGNED16, a16}});
                                EXPECT(pd != nil && pu != nil, "failed bf16 hc m31 m16 PSOs");
                                std::memset([ba16 contents], 0, M_MAX * RF * 2u);
                                std::memset([binj16 contents], 0, M_MAX * HCF * 4u);
                                std::memset([bx16 contents], 0, M_MAX * DF * 2u);
                                id<MTLCommandBuffer> cb = [q commandBuffer];
                                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                                [enc setComputePipelineState:pd];
                                [enc setBuffer:wdn_b offset:0 atIndex:0]; [enc setBuffer:bh16 offset:0 atIndex:1];
                                [enc setBuffer:wn_b offset:0 atIndex:2]; [enc setBuffer:ba16 offset:0 atIndex:3];
                                [enc setBuffer:binj16 offset:0 atIndex:4]; [enc setBuffer:brinv16 offset:0 atIndex:5];
                                [enc setBytes:&m_arg length:4 atIndex:6]; [enc setBytes:&eps length:4 atIndex:7];
                                [enc dispatchThreadgroups:MTLSizeMake((N_cur + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                                [enc setComputePipelineState:pu];
                                [enc setBuffer:wup_b offset:0 atIndex:0]; [enc setBuffer:ba16 offset:0 atIndex:1];
                                [enc setBuffer:bh16 offset:0 atIndex:2]; [enc setBuffer:wn_b offset:0 atIndex:3];
                                [enc setBuffer:brinv16 offset:0 atIndex:4]; [enc setBuffer:bx16 offset:0 atIndex:5];
                                [enc setBytes:&m_arg length:4 atIndex:6];
                                [enc dispatchThreadgroups:MTLSizeMake(DF / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(HCF * 32u, 1, 1)];
                                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                                const uint16_t* ap = reinterpret_cast<const uint16_t*>([ba16 contents]);
                                const float* ip = reinterpret_cast<const float*>([binj16 contents]);
                                const __fp16* xp = reinterpret_cast<const __fp16*>([bx16 contents]);
                                float mea = 0.0f, mei = 0.0f, mex = 0.0f;
                                for (uint32_t i = 0; i < m_arg * RF; ++i) mea = std::max(mea, std::fabs(f32_from_bf16(ap[i]) - a_ref[i]));
                                if (comb) for (uint32_t i = 0; i < m_arg * HCF; ++i) mei = std::max(mei, std::fabs(ip[i] - inj_ref[i]));
                                for (uint32_t i = 0; i < m_arg * DF; ++i) mex = std::max(mex, std::fabs(float(xp[i]) - x_ref[i]));
                                EXPECT(mea < 1.5e-2f && mei < 1.5e-2f && mex < 1.5e-2f,
                                       "bf16_hc m31 m16(M=%u,comb=%d,a16=%d) err a=%.5f inj=%.5f x=%.5f",
                                       m_arg, comb ? 1 : 0, a16 ? 1 : 0, mea, mei, mex);
                            }
                        }
                    }
                    // Q8_HC M=12, 16 parity (tfc_hc_downv_q8_m16 + tfc_hc_upv_q8_m16)
                    {
                        const size_t dn_q8_c_sz = mi::TileQ4Cache::tile_nbytes(NF, KF, mi::TileKind::Q8_HC);
                        const size_t dn_q8_f_sz = mi::TileQ4Cache::tile_nbytes(RF, KF, mi::TileKind::Q8_HC);
                        const size_t up_q8_sz = mi::TileQ4Cache::tile_nbytes(KF, RF, mi::TileKind::Q8_HC);
                        id<MTLBuffer> b_dn_q8_c = [dev newBufferWithLength:dn_q8_c_sz options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_dn_q8_f = [dev newBufferWithLength:dn_q8_f_sz options:MTLResourceStorageModeShared];
                        id<MTLBuffer> b_up_q8   = [dev newBufferWithLength:up_q8_sz   options:MTLResourceStorageModeShared];
                        mi::TileQ4Cache::repack_q8_hc(reinterpret_cast<const uint8_t*>([wdn_b contents]), NF, nullptr, 0u, KF,
                                                      reinterpret_cast<uint8_t*>([b_dn_q8_c contents]));
                        mi::TileQ4Cache::repack_q8_hc(reinterpret_cast<const uint8_t*>([wdn_b contents]), RF, nullptr, 0u, KF,
                                                      reinterpret_cast<uint8_t*>([b_dn_q8_f contents]));
                        mi::TileQ4Cache::repack_q8_hc(reinterpret_cast<const uint8_t*>([wup_b contents]), KF, nullptr, 0u, RF,
                                                      reinterpret_cast<uint8_t*>([b_up_q8 contents]));
                        for (uint32_t m_arg : {12u, 16u}) {
                            for (bool comb : {true, false}) {
                                const uint32_t N_cur = RF + (comb ? HCF : 0u);
                                id<MTLBuffer> cur_dn = comb ? b_dn_q8_c : b_dn_q8_f;
                                for (bool a16 : {false, true}) {
                                    id<MTLComputePipelineState> pd = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                                        dev, "test_tfc_m16_q8", hc_lib31, "tfc_hc_downv_q8_m16", u32_f,
                                        {{mi::fc::FC_ALIGNED16, a16}, {mi::fc::FC_ADD_RESIDUAL, comb}});
                                    id<MTLComputePipelineState> pu = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                                        dev, "test_tfc_m16_q8", hc_lib31, "tfc_hc_upv_q8_m16", u32_f, {});
                                    EXPECT(pd != nil && pu != nil, "failed q8 hc m16 PSOs");
                                    std::memset([ba16 contents], 0, M_MAX * RF * 2u);
                                    std::memset([binj16 contents], 0, M_MAX * HCF * 4u);
                                    std::memset([bx16 contents], 0, M_MAX * DF * 2u);
                                    id<MTLCommandBuffer> cb = [q commandBuffer];
                                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                                    [enc setComputePipelineState:pd];
                                    [enc setBuffer:cur_dn offset:0 atIndex:0]; [enc setBuffer:bh16 offset:0 atIndex:1];
                                    [enc setBuffer:wn_b offset:0 atIndex:2]; [enc setBuffer:ba16 offset:0 atIndex:3];
                                    [enc setBuffer:binj16 offset:0 atIndex:4]; [enc setBuffer:brinv16 offset:0 atIndex:5];
                                    [enc setBytes:&m_arg length:4 atIndex:6]; [enc setBytes:&eps length:4 atIndex:7];
                                    [enc dispatchThreadgroups:MTLSizeMake((N_cur + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                                    [enc setComputePipelineState:pu];
                                    [enc setBuffer:b_up_q8 offset:0 atIndex:0]; [enc setBuffer:ba16 offset:0 atIndex:1];
                                    [enc setBuffer:bh16 offset:0 atIndex:2]; [enc setBuffer:wn_b offset:0 atIndex:3];
                                    [enc setBuffer:brinv16 offset:0 atIndex:4]; [enc setBuffer:bx16 offset:0 atIndex:5];
                                    [enc setBytes:&m_arg length:4 atIndex:6];
                                    [enc dispatchThreadgroups:MTLSizeMake(DF / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(HCF * 32u, 1, 1)];
                                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                                    const __fp16* ap = reinterpret_cast<const __fp16*>([ba16 contents]);
                                    const float* ip = reinterpret_cast<const float*>([binj16 contents]);
                                    const __fp16* xp = reinterpret_cast<const __fp16*>([bx16 contents]);
                                    float mea = 0.0f, mei = 0.0f, mex = 0.0f;
                                    for (uint32_t i = 0; i < m_arg * RF; ++i) mea = std::max(mea, std::fabs(float(ap[i]) - a_ref[i]));
                                    if (comb) for (uint32_t i = 0; i < m_arg * HCF; ++i) mei = std::max(mei, std::fabs(ip[i] - inj_ref[i]));
                                    for (uint32_t i = 0; i < m_arg * DF; ++i) mex = std::max(mex, std::fabs(float(xp[i]) - x_ref[i]));
                                    EXPECT(mea < 2e-2f && mei < 2e-2f && mex < 2e-2f,
                                           "q8_hc m16(M=%u,comb=%d,a16=%d) vs_bf16 err a=%.5f inj=%.5f x=%.5f",
                                           m_arg, comb ? 1 : 0, a16 ? 1 : 0, mea, mei, mex);
                                }
                            }
                        }
                    }
                }
            }

            // 11d: Q8_g32 (tfc_head_q8_mma16_max) and Q4_g64 (tfc_head_mma16_max) LM Head at M=12, 16
            {
                constexpr uint32_t N = 135u, K = 256u, MAXM = 16u;
                struct ArgOut { uint32_t idx; float val; };
                const uint32_t ntg = (N + 31u) / 32u;
                id<MTLBuffer> bx = [dev newBufferWithLength:MAXM * K * 2u options:MTLResourceStorageModeShared];
                id<MTLBuffer> by = [dev newBufferWithLength:MAXM * N * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bp = [dev newBufferWithLength:MAXM * ntg * sizeof(ArgOut) options:MTLResourceStorageModeShared];
                __fp16* xp = reinterpret_cast<__fp16*>([bx contents]);
                std::vector<float> xf(MAXM * K);
                for (uint32_t i = 0; i < MAXM * K; ++i) { xp[i] = static_cast<__fp16>(-0.5f + ((next_u32() & 1023u) / 1023.0f)); xf[i] = float(xp[i]); }

                // Q8_g32
                {
                    const uint32_t kw = K >> 2u, kg = K >> 5u;
                    std::vector<uint32_t> w(N * kw); std::vector<uint16_t> s(N * kg), b(N * kg);
                    for (auto& v : w) v = next_u32();
                    for (size_t i = 0; i < s.size(); ++i) {
                        s[i] = bf16_from_f32(0.0005f + 0.003f * ((next_u32() & 255u) / 255.0f));
                        b[i] = bf16_from_f32(-0.4f + 0.8f * ((next_u32() & 255u) / 255.0f));
                    }
                    id<MTLBuffer> bw = [dev newBufferWithBytes:w.data() length:w.size() * 4u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bs = [dev newBufferWithBytes:s.data() length:s.size() * 2u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bb = [dev newBufferWithBytes:b.data() length:b.size() * 2u options:MTLResourceStorageModeShared];
                    auto dot8 = [&](const float* x, uint32_t row) {
                        double acc = 0.0;
                        for (uint32_t g = 0; g < kg; ++g) {
                            const double sc = f32_from_bf16(s[row * kg + g]), bi = f32_from_bf16(b[row * kg + g]);
                            for (uint32_t wi = 0; wi < 8u; ++wi) {
                                const uint32_t wd = w[row * kw + g * 8u + wi];
                                for (uint32_t c = 0; c < 4u; ++c) acc += (double((wd >> (8u * c)) & 0xFFu) * sc + bi) * double(x[g * 32u + wi * 4u + c]);
                            }
                        }
                        return acc;
                    };
                    id<MTLComputePipelineState> p16 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                        dev, "test_tfc_m16", head_lib, "tfc_head_q8_mma16_max",
                        {{mi::fc::FC_DIM_N, N}, {mi::fc::FC_DIM_K, K}, {mi::fc::FC_GROUP_SIZE, 32u}},
                        {{mi::fc::FC_ALIGNED16, true}});
                    id<MTLComputePipelineState> p16_a2 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                        dev, "test_tfc_m16_a2", head_lib, "tfc_head_q8_mma16_max_a2",
                        {{mi::fc::FC_DIM_N, N}, {mi::fc::FC_DIM_K, K}, {mi::fc::FC_GROUP_SIZE, 32u}},
                        {{mi::fc::FC_ALIGNED16, false}});
                    EXPECT(p16 != nil && p16_a2 != nil, "failed tfc_head_q8_mma16_max[_a2]");
                    id<MTLBuffer> bw_a2 = [dev newBufferWithLength:w.size() * 4u + 2u options:MTLResourceStorageModeShared];
                    std::memcpy(reinterpret_cast<uint8_t*>([bw_a2 contents]) + 2u, w.data(), w.size() * 4u);
                    for (uint32_t M : {12u, 16u}) {
                        for (int tier = 0; tier < 2; ++tier) {
                            QmmP qp{M, N, K, 0u};
                            id<MTLCommandBuffer> cb = [q commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            [enc setComputePipelineState:(tier == 0 ? p16 : p16_a2)];
                            [enc setBuffer:(tier == 0 ? bw : bw_a2) offset:(tier == 0 ? 0u : 2u) atIndex:0];
                            [enc setBuffer:bs offset:0 atIndex:1];
                            [enc setBuffer:bb offset:0 atIndex:2]; [enc setBuffer:bx offset:0 atIndex:3];
                            [enc setBuffer:by offset:0 atIndex:4]; [enc setBuffer:bp offset:0 atIndex:5];
                            [enc setBytes:&qp length:sizeof(qp) atIndex:6];
                            [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                            const float* yp = reinterpret_cast<const float*>([by contents]);
                            const ArgOut* pp = reinterpret_cast<const ArgOut*>([bp contents]);
                            float me = 0.0f;
                            for (uint32_t r = 0; r < M; ++r) {
                                for (uint32_t tg = 0; tg < ntg; ++tg) {
                                    float bv = -1e30f; uint32_t bi = 0;
                                    for (uint32_t l = 0; l < 32u && tg * 32u + l < N; ++l) {
                                        const uint32_t gn = tg * 32u + l;
                                        me = std::max(me, std::fabs(yp[r * N + gn] - float(dot8(xf.data() + r * K, gn))));
                                        if (yp[r * N + gn] > bv) { bv = yp[r * N + gn]; bi = gn; }
                                    }
                                    const ArgOut& ao = pp[r * ntg + tg];
                                    EXPECT(ao.idx == bi && std::fabs(ao.val - bv) < 1e-5f, "q8_mma16(t=%d) argmax mismatch M=%u r=%u tg=%u", tier, M, r, tg);
                                }
                            }
                            EXPECT(me < 1.5e-2f, "q8_mma16(t=%d) M=%u max_err=%.5f", tier, M, me);
                        }
                    }
                }
                // Q4_g64
                {
                    const uint32_t kw = K >> 3u, kg = K >> 6u;
                    std::vector<uint32_t> w(N * kw); std::vector<uint16_t> s(N * kg), b(N * kg);
                    for (auto& v : w) v = next_u32();
                    for (size_t i = 0; i < s.size(); ++i) {
                        s[i] = bf16_from_f32(0.01f + 0.03f * ((next_u32() & 255u) / 255.0f));
                        b[i] = bf16_from_f32(-0.2f + 0.4f * ((next_u32() & 255u) / 255.0f));
                    }
                    id<MTLBuffer> bw = [dev newBufferWithBytes:w.data() length:w.size() * 4u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bs = [dev newBufferWithBytes:s.data() length:s.size() * 2u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bb = [dev newBufferWithBytes:b.data() length:b.size() * 2u options:MTLResourceStorageModeShared];
                    auto dot4 = [&](const float* x, uint32_t row) {
                        double acc = 0.0;
                        for (uint32_t g = 0; g < kg; ++g) {
                            const double sc = f32_from_bf16(s[row * kg + g]), bi = f32_from_bf16(b[row * kg + g]);
                            for (uint32_t wi = 0; wi < 8u; ++wi) {
                                const uint32_t wd = w[row * kw + g * 8u + wi];
                                for (uint32_t nb = 0; nb < 8u; ++nb) acc += (double((wd >> (4u * nb)) & 0xFu) * sc + bi) * double(x[g * 64u + wi * 8u + nb]);
                            }
                        }
                        return acc;
                    };
                    id<MTLComputePipelineState> p16 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                        dev, "test_tfc_m16", head_lib, "tfc_head_mma16_max",
                        {{mi::fc::FC_DIM_N, N}, {mi::fc::FC_DIM_K, K}, {mi::fc::FC_GROUP_SIZE, 64u}},
                        {{mi::fc::FC_ALIGNED16, true}});
                    EXPECT(p16 != nil, "failed tfc_head_mma16_max");
                    for (uint32_t M : {12u, 16u}) {
                        QmmP qp{M, N, K, 0u};
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:p16];
                        [enc setBuffer:bw offset:0 atIndex:0]; [enc setBuffer:bs offset:0 atIndex:1];
                        [enc setBuffer:bb offset:0 atIndex:2]; [enc setBuffer:bx offset:0 atIndex:3];
                        [enc setBuffer:by offset:0 atIndex:4]; [enc setBuffer:bp offset:0 atIndex:5];
                        [enc setBytes:&qp length:sizeof(qp) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        const float* yp = reinterpret_cast<const float*>([by contents]);
                        const ArgOut* pp = reinterpret_cast<const ArgOut*>([bp contents]);
                        float me = 0.0f;
                        for (uint32_t r = 0; r < M; ++r) {
                            for (uint32_t tg = 0; tg < ntg; ++tg) {
                                float bv = -1e30f; uint32_t bi = 0;
                                for (uint32_t l = 0; l < 32u && tg * 32u + l < N; ++l) {
                                    const uint32_t gn = tg * 32u + l;
                                    me = std::max(me, std::fabs(yp[r * N + gn] - float(dot4(xf.data() + r * K, gn))));
                                    if (yp[r * N + gn] > bv) { bv = yp[r * N + gn]; bi = gn; }
                                }
                                const ArgOut& ao = pp[r * ntg + tg];
                                EXPECT(ao.idx == bi && std::fabs(ao.val - bv) < 1e-5f, "q4_mma16 argmax mismatch M=%u r=%u tg=%u", M, r, tg);
                            }
                        }
                        EXPECT(me < 1.5e-2f, "q4_mma16 M=%u max_err=%.5f", M, me);
                    }
                }
            }

            // 11e: MoE M=12, 16 end-to-end production decode path: router_nb_m16 (and router_m16) + topk + f_gu + f_dn (g32 and g64)
            for (uint32_t gs : {32u, 64u}) {
                constexpr uint32_t D = 1024u, E = 64u, KT = 4u, I = 512u, HC = 4u, MAXM = 16u;
                struct Q4E {
                    uint32_t En, O, Kn, gs;
                    std::vector<uint32_t> w; std::vector<uint16_t> s, b;
                    id<MTLBuffer> bw = nil, bs = nil, bb = nil;
                    double dot(uint32_t e, const float* x, uint32_t row) const {
                        const uint32_t kw = Kn / 8u, ng = Kn / gs, wpg = gs / 8u;
                        const size_t r0 = size_t(e) * O + row;
                        double acc = 0.0;
                        for (uint32_t g = 0; g < ng; ++g) {
                            uint32_t su = uint32_t(s[r0 * ng + g]) << 16u, bu = uint32_t(b[r0 * ng + g]) << 16u;
                            float sc = 0.0f, bi = 0.0f; std::memcpy(&sc, &su, 4); std::memcpy(&bi, &bu, 4);
                            for (uint32_t wi = 0; wi < wpg; ++wi) {
                                const uint32_t wd = w[r0 * kw + g * wpg + wi];
                                for (uint32_t nb = 0; nb < 8u; ++nb)
                                    acc += (double((wd >> (4u * nb)) & 0xFu) * double(sc) + double(bi)) * double(x[g * gs + wi * 8u + nb]);
                            }
                        }
                        return acc;
                    }
                };
                auto mk_e = [&](uint32_t en, uint32_t o, uint32_t kn) {
                    Q4E m{en, o, kn, gs, std::vector<uint32_t>(size_t(en) * o * (kn / 8u)),
                          std::vector<uint16_t>(size_t(en) * o * (kn / gs)),
                          std::vector<uint16_t>(size_t(en) * o * (kn / gs)), nil, nil, nil};
                    for (auto& wd : m.w) wd = next_u32();
                    for (size_t i = 0; i < m.s.size(); ++i) {
                        m.s[i] = bf16_from_f32(0.008f + 0.014f * ((next_u32() & 255u) / 255.0f));
                        m.b[i] = bf16_from_f32(-0.08f + 0.16f * ((next_u32() & 255u) / 255.0f));
                    }
                    m.bw = [dev newBufferWithBytes:m.w.data() length:m.w.size() * 4u options:MTLResourceStorageModeShared];
                    m.bs = [dev newBufferWithBytes:m.s.data() length:m.s.size() * 2u options:MTLResourceStorageModeShared];
                    m.bb = [dev newBufferWithBytes:m.b.data() length:m.b.size() * 2u options:MTLResourceStorageModeShared];
                    return m;
                };
                std::vector<uint16_t> wr(E * D);
                for (auto& v : wr) v = bf16_from_f32(-0.08f + 0.16f * ((next_u32() & 1023u) / 1023.0f));
                id<MTLBuffer> bwr = [dev newBufferWithBytes:wr.data() length:wr.size() * 2u options:MTLResourceStorageModeShared];
                Q4E wsr = mk_e(1u, 1u, D), wsg = mk_e(1u, I, D), wsu = mk_e(1u, I, D), wsd = mk_e(1u, D, I);
                Q4E wg = mk_e(E, I, D), wu = mk_e(E, I, D), wd = mk_e(E, D, I);
                id<MTLBuffer> bx   = [dev newBufferWithLength:MAXM * D * 2u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bl   = [dev newBufferWithLength:MAXM * E * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bsg  = [dev newBufferWithLength:MAXM * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bidx = [dev newBufferWithLength:MAXM * KT * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bwt  = [dev newBufferWithLength:MAXM * KT * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bmid = [dev newBufferWithLength:MAXM * (KT + 1u) * I * 2u options:MTLResourceStorageModeShared];
                id<MTLBuffer> by   = [dev newBufferWithLength:MAXM * D * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bh   = [dev newBufferWithLength:MAXM * HC * D * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> binj = [dev newBufferWithLength:MAXM * HC * 4u options:MTLResourceStorageModeShared];
                __fp16* xp = reinterpret_cast<__fp16*>([bx contents]);
                std::vector<float> xf(MAXM * D), h0(MAXM * HC * D), inj(MAXM * HC);
                for (uint32_t i = 0; i < MAXM * D; ++i) { xp[i] = static_cast<__fp16>(-0.4f + 0.8f * ((next_u32() & 1023u) / 1023.0f)); xf[i] = float(xp[i]); }
                for (auto& v : h0) v = -0.5f + ((next_u32() & 1023u) / 1023.0f);
                for (auto& v : inj) v = 0.2f + 1.2f * ((next_u32() & 255u) / 255.0f);
                std::memcpy([binj contents], inj.data(), inj.size() * 4u);

                std::vector<std::pair<uint32_t, uint32_t>> u32 = {
                    {mi::fc::FC_DIM_D, D}, {mi::fc::FC_NUM_EXPERTS, E}, {mi::fc::FC_TOP_K, KT}, {mi::fc::FC_DIM_INTER, I}
                };
                if (gs != 64u) u32.emplace_back(mi::fc::FC_GROUP_SIZE, gs);
                auto u32_hc = u32; u32_hc.emplace_back(mi::fc::FC_HC_BRANCHES, HC);
                auto mkp = [&](const char* fn, const std::vector<std::pair<uint32_t, uint32_t>>& u, bool has_a16) {
                    std::vector<std::pair<uint32_t, bool>> bc;
                    if (has_a16) bc.emplace_back(mi::fc::FC_ALIGNED16, true);
                    return (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(dev, "test_tfc_m16", moe_lib, fn, u, bc);
                };
                id<MTLComputePipelineState> prt_nb = mkp("tfc_q4d_moe_router_nb_m16", u32, true);
                id<MTLComputePipelineState> prt_fb = mkp("tfc_q4d_moe_router_m16", u32, true);
                id<MTLComputePipelineState> ptk    = mkp("tfc_q4d_moe_topk_epl2_k4", u32, false);
                id<MTLComputePipelineState> pgu    = mkp("tfc_q4d_moe_gu_r2_nsg4", u32, true);
                id<MTLComputePipelineState> pdn    = mkp("tfc_q4d_moe_dn_np2_nsg4", u32_hc, true);
                EXPECT(prt_nb && prt_fb && ptk && pgu && pdn, "failed MoE m16 decode PSOs (gs=%u)", gs);

                for (int use_nb = 0; use_nb < 2; ++use_nb) {
                    for (uint32_t M : {12u, 16u}) {
                        std::memcpy([bh contents], h0.data(), h0.size() * 4u);
                        std::memset([bmid contents], 0, MAXM * (KT + 1u) * I * 2u);
                        uint32_t rt = M;
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:(use_nb ? prt_nb : prt_fb)];
                        [enc setBuffer:bwr offset:0 atIndex:0]; [enc setBuffer:bx offset:0 atIndex:1]; [enc setBuffer:bl offset:0 atIndex:2];
                        [enc setBuffer:wsr.bw offset:0 atIndex:3]; [enc setBuffer:wsr.bs offset:0 atIndex:4]; [enc setBuffer:wsr.bb offset:0 atIndex:5];
                        [enc setBuffer:bsg offset:0 atIndex:6]; [enc setBytes:&rt length:4 atIndex:7];
                        [enc setBuffer:wsg.bw offset:0 atIndex:8]; [enc setBuffer:wsg.bs offset:0 atIndex:9]; [enc setBuffer:wsg.bb offset:0 atIndex:10];
                        [enc setBuffer:wsu.bw offset:0 atIndex:11]; [enc setBuffer:wsu.bs offset:0 atIndex:12]; [enc setBuffer:wsu.bb offset:0 atIndex:13];
                        [enc setBuffer:bmid offset:0 atIndex:14];
                        if (use_nb) [enc dispatchThreadgroups:MTLSizeMake(E / 8u + 1u + I / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        else        [enc dispatchThreadgroups:MTLSizeMake(E / 2u + 1u + I / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [enc setComputePipelineState:ptk];
                        [enc setBuffer:bl offset:0 atIndex:0]; [enc setBuffer:bidx offset:0 atIndex:1]; [enc setBuffer:bwt offset:0 atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        [enc setComputePipelineState:pgu];
                        [enc setBuffer:wg.bw offset:0 atIndex:0]; [enc setBuffer:wg.bs offset:0 atIndex:1]; [enc setBuffer:wg.bb offset:0 atIndex:2];
                        [enc setBuffer:wu.bw offset:0 atIndex:3]; [enc setBuffer:wu.bs offset:0 atIndex:4]; [enc setBuffer:wu.bb offset:0 atIndex:5];
                        [enc setBuffer:bx offset:0 atIndex:6]; [enc setBuffer:bidx offset:0 atIndex:7]; [enc setBuffer:bmid offset:0 atIndex:8];
                        [enc setBytes:&rt length:4 atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake(I / 8u, M * KT, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [enc setComputePipelineState:pdn];
                        [enc setBuffer:wd.bw offset:0 atIndex:0]; [enc setBuffer:wd.bs offset:0 atIndex:1]; [enc setBuffer:wd.bb offset:0 atIndex:2];
                        [enc setBuffer:wsd.bw offset:0 atIndex:3]; [enc setBuffer:wsd.bs offset:0 atIndex:4]; [enc setBuffer:wsd.bb offset:0 atIndex:5];
                        [enc setBuffer:bmid offset:0 atIndex:6]; [enc setBuffer:bidx offset:0 atIndex:7];
                        [enc setBuffer:bwt offset:0 atIndex:8]; [enc setBuffer:bsg offset:0 atIndex:9]; [enc setBuffer:by offset:0 atIndex:10];
                        [enc setBytes:&rt length:4 atIndex:11];
                        [enc setBuffer:bh offset:0 atIndex:12]; [enc setBuffer:binj offset:0 atIndex:13];
                        [enc dispatchThreadgroups:MTLSizeMake(D / 16u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                        const float* lp   = reinterpret_cast<const float*>([bl contents]);
                        const float* sgp  = reinterpret_cast<const float*>([bsg contents]);
                        const uint32_t* ip = reinterpret_cast<const uint32_t*>([bidx contents]);
                        const float* wtp  = reinterpret_cast<const float*>([bwt contents]);
                        const __fp16* midp = reinterpret_cast<const __fp16*>([bmid contents]);
                        const float* yp   = reinterpret_cast<const float*>([by contents]);
                        const float* hp   = reinterpret_cast<const float*>([bh contents]);
                        float me_l = 0.0f, me_sg = 0.0f, me_shmid = 0.0f, me_rtmid = 0.0f, me_y = 0.0f, me_h = 0.0f;
                        for (uint32_t r = 0; r < M; ++r) {
                            for (uint32_t e = 0; e < E; ++e) {
                                double acc = 0.0;
                                for (uint32_t k = 0; k < D; ++k) acc += double(f32_from_bf16(wr[e * D + k])) * double(xf[r * D + k]);
                                me_l = std::max(me_l, std::fabs(lp[r * E + e] - float(acc)));
                            }
                            const float sg_ref = float(sig_d(wsr.dot(0u, xf.data() + r * D, 0u)));
                            me_sg = std::max(me_sg, std::fabs(sgp[r] - sg_ref));
                            std::vector<float> sh_mid(I);
                            for (uint32_t o = 0; o < I; ++o) {
                                sh_mid[o] = float(__fp16(silu_d(wsg.dot(0u, xf.data() + r * D, o)) * wsu.dot(0u, xf.data() + r * D, o)));
                                me_shmid = std::max(me_shmid, std::fabs(float(midp[(M * KT + r) * I + o]) - sh_mid[o]));
                            }
                            std::vector<std::vector<float>> rt_mid(KT, std::vector<float>(I));
                            for (uint32_t k = 0; k < KT; ++k) {
                                const uint32_t ex = ip[r * KT + k];
                                for (uint32_t o = 0; o < I; ++o) {
                                    rt_mid[k][o] = float(__fp16(silu_d(wg.dot(ex, xf.data() + r * D, o)) * wu.dot(ex, xf.data() + r * D, o)));
                                    me_rtmid = std::max(me_rtmid, std::fabs(float(midp[(r * KT + k) * I + o]) - rt_mid[k][o]));
                                }
                            }
                            for (uint32_t o = 0; o < D; ++o) {
                                double acc = double(sg_ref) * wsd.dot(0u, sh_mid.data(), o);
                                for (uint32_t k = 0; k < KT; ++k)
                                    acc += double(wtp[r * KT + k]) * wd.dot(ip[r * KT + k], rt_mid[k].data(), o);
                                me_y = std::max(me_y, std::fabs(yp[r * D + o] - float(acc)));
                                for (uint32_t s = 0; s < HC; ++s) {
                                    const size_t ho = (size_t(r) * HC + s) * D + o;
                                    me_h = std::max(me_h, std::fabs(hp[ho] - (h0[ho] + float(acc) * inj[r * HC + s])));
                                }
                            }
                        }
                        EXPECT(me_l < 1.5e-2f && me_sg < 1e-2f && me_shmid < 2e-2f && me_rtmid < 2e-2f && me_y < 3e-2f && me_h < 4e-2f,
                               "MoE m16 decode(nb=%d,gs=%u,M=%u) err l=%.5f sg=%.5f shmid=%.5f rtmid=%.5f y=%.5f h=%.5f",
                               use_nb, gs, M, me_l, me_sg, me_shmid, me_rtmid, me_y, me_h);
                    }
                }
            }
            std::printf("test_tfc_shaders: M=12, 16 Qwen4 Verify (Tile320, BF16 HC m31, Q8/Q4 head, MoE decode) parity OK\n");

            // 12. Wave 1 Metal 4 Grouped Batched MoE (M=4..32), Stream-Split Q8/BF16 HC (M=4..32),
            //     Q8/Q4 LM Head (M=17..32), and Tile320 out_inj m8 multi-tile parity + Mtl4Runner indirect dispatch.
            {
                // 12a: Production q4m::Moe grouped vs per-slot vs CPU reference (M=4, 8, 12, 16, 24, 32; g32 & g64;
                //      both sparse routing [cnt<=2] and concentrated routing [cnt=3..32]; Metal 3 & Metal 4 indirect).
                mi::MetalContext m4_ctx;
                mi::Mtl4Runner m4;
                const bool m4_ok = m4.init(m4_ctx, /*max_split_cbs=*/4u, /*params_ring_bytes=*/512u << 10);
                for (uint32_t gs : {32u, 64u}) {
                    constexpr uint32_t D = 1024u, E = 64u, KT = 4u, I = 512u, HC = 4u, MAXM = 32u;
                    auto mk_tv = [](id<MTLBuffer> buf, mi::DType dt, std::vector<int64_t> sh, size_t off = 0u) {
                        mi::TensorView tv;
                        tv.buffer = buf;
                        tv.dtype = dt;
                        tv.shape = std::move(sh);
                        tv.offset = off;
                        return tv;
                    };
                    auto mk_q4w = [&](uint32_t en, uint32_t o, uint32_t kn, std::vector<uint32_t>& wv,
                                      std::vector<uint16_t>& sv, std::vector<uint16_t>& bv, size_t w_off = 0u) -> q4m::Q4W {
                        const uint32_t kw = kn / 8u, ng = kn / gs;
                        const size_t rows = size_t(std::max(1u, en)) * o;
                        wv.resize(rows * kw);
                        sv.resize(rows * ng);
                        bv.resize(rows * ng);
                        for (auto& wd : wv) wd = next_u32();
                        for (size_t i = 0; i < sv.size(); ++i) {
                            const float sc = 0.008f + 0.014f * ((next_u32() & 255u) / 255.0f);
                            sv[i] = bf16_from_f32(sc);
                            bv[i] = bf16_from_f32(-7.5f * sc + (-0.02f + 0.04f * ((next_u32() & 255u) / 255.0f)));
                        }
                        id<MTLBuffer> bw = [dev newBufferWithLength:wv.size() * 4u + w_off options:MTLResourceStorageModeShared];
                        std::memcpy(reinterpret_cast<uint8_t*>([bw contents]) + w_off, wv.data(), wv.size() * 4u);
                        id<MTLBuffer> bs = [dev newBufferWithBytes:sv.data() length:sv.size() * 2u options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bb = [dev newBufferWithBytes:bv.data() length:bv.size() * 2u options:MTLResourceStorageModeShared];
                        q4m::Q4W out;
                        out.experts = en;
                        out.out = o;
                        out.in = kn;
                        out.bits = 4u;
                        out.group_size = gs;
                        std::vector<int64_t> sh_w = (en > 0u) ? std::vector<int64_t>{en, o, kw} : std::vector<int64_t>{o, kw};
                        std::vector<int64_t> sh_s = (en > 0u) ? std::vector<int64_t>{en, o, ng} : std::vector<int64_t>{o, ng};
                        out.w = mk_tv(bw, mi::DType::U32, sh_w, w_off);
                        out.s = mk_tv(bs, mi::DType::BF16, sh_s, 0u);
                        out.b = mk_tv(bb, mi::DType::BF16, sh_s, 0u);
                        return out;
                    };
                    std::vector<uint32_t> wg_w, wu_w, wd_w, wsg_w, wsu_w, wsd_w, wsr_w;
                    std::vector<uint16_t> wg_s, wg_b, wu_s, wu_b, wd_s, wd_b, wsg_s, wsg_b, wsu_s, wsu_b, wsd_s, wsd_b, wsr_s, wsr_b;
                    // Also test _a2 (2-byte offset) for gs==64 to cover both aligned16 and _a2 grouped tiers.
                    const size_t w_off = (gs == 64u) ? 2u : 0u;
                    q4m::MoeWeights mw;
                    mw.gate      = mk_q4w(E, I, D, wg_w, wg_s, wg_b, w_off);
                    mw.up        = mk_q4w(E, I, D, wu_w, wu_s, wu_b, w_off);
                    mw.down      = mk_q4w(E, D, I, wd_w, wd_s, wd_b, w_off);
                    mw.sh_gate   = mk_q4w(0u, I, D, wsg_w, wsg_s, wsg_b, w_off);
                    mw.sh_up     = mk_q4w(0u, I, D, wsu_w, wsu_s, wsu_b, w_off);
                    mw.sh_down   = mk_q4w(0u, D, I, wsd_w, wsd_s, wsd_b, w_off);
                    mw.sh_router = mk_q4w(0u, 1u, D, wsr_w, wsr_s, wsr_b, w_off);

                    std::vector<uint16_t> wr_sparse(E * D), wr_conc(E * D);
                    for (uint32_t e = 0; e < E; ++e) {
                        for (uint32_t k = 0; k < D; ++k) {
                            wr_sparse[e * D + k] = bf16_from_f32(-0.08f + 0.16f * ((next_u32() & 1023u) / 1023.0f));
                            // Concentrated: boost experts 0..3 strongly so all M tokens hit the same 4 experts (cnt = M <= 32).
                            float v = -0.02f + 0.04f * ((next_u32() & 1023u) / 1023.0f);
                            if (e < KT && k < 16u) v = 0.6f + 0.05f * float(e);
                            wr_conc[e * D + k] = bf16_from_f32(v);
                        }
                    }
                    id<MTLBuffer> bwr_sp = [dev newBufferWithBytes:wr_sparse.data() length:wr_sparse.size() * 2u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bwr_co = [dev newBufferWithBytes:wr_conc.data() length:wr_conc.size() * 2u options:MTLResourceStorageModeShared];

                    q4m::Moe moe;
                    q4m::Dims md{};
                    md.D = D; md.E = E; md.K = KT; md.I = I; md.SI = I; md.HC = HC; md.max_rows = 64u; md.q4_group_size = gs;
                    moe.init(dev, md);

                    id<MTLBuffer> bx   = [dev newBufferWithLength:MAXM * D * 2u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> by_g = [dev newBufferWithLength:MAXM * D * 4u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> by_p = [dev newBufferWithLength:MAXM * D * 4u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bh_g = [dev newBufferWithLength:MAXM * HC * D * 4u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bh_p = [dev newBufferWithLength:MAXM * HC * D * 4u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> binj = [dev newBufferWithLength:MAXM * HC * 4u options:MTLResourceStorageModeShared];
                    __fp16* xp = reinterpret_cast<__fp16*>([bx contents]);
                    std::vector<float> h0(MAXM * HC * D), inj(MAXM * HC);
                    for (uint32_t r = 0; r < MAXM; ++r) {
                        for (uint32_t k = 0; k < D; ++k) {
                            float v = -0.4f + 0.8f * ((next_u32() & 1023u) / 1023.0f);
                            if (k < 16u) v = 0.5f + 0.01f * float(k);
                            xp[r * D + k] = static_cast<__fp16>(v);
                        }
                    }
                    for (auto& v : h0) v = -0.5f + ((next_u32() & 1023u) / 1023.0f);
                    for (auto& v : inj) v = 0.2f + 1.2f * ((next_u32() & 255u) / 255.0f);
                    std::memcpy([binj contents], inj.data(), inj.size() * 4u);

                    for (int conc = 0; conc < 2; ++conc) {
                        mw.router = mk_tv(conc ? bwr_co : bwr_sp, mi::DType::BF16, {E, D}, 0u);
                        for (uint32_t M : {4u, 8u, 12u, 16u, 24u, 32u}) {
                            // Run per-slot reference
                            mi::engine_rt().moe_batched.store(static_cast<int>(mi::MoeBatched::PerSlot), std::memory_order_relaxed);
                            std::memcpy([bh_p contents], h0.data(), M * HC * D * 4u);
                            {
                                id<MTLCommandBuffer> cb = [q commandBuffer];
                                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                                EXPECT(moe.encode_inject(enc, mw, bx, by_p, bh_p, binj, M), "per-slot encode_inject failed M=%u", M);
                                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                            }
                            // Run grouped (Metal 3)
                            mi::engine_rt().moe_batched.store(static_cast<int>(mi::MoeBatched::Grouped), std::memory_order_relaxed);
                            std::memcpy([bh_g contents], h0.data(), M * HC * D * 4u);
                            {
                                id<MTLCommandBuffer> cb = [q commandBuffer];
                                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                                EXPECT(moe.encode_inject(enc, mw, bx, by_g, bh_g, binj, M), "grouped encode_inject failed M=%u", M);
                                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                            }
                            const float* yp = reinterpret_cast<const float*>([by_p contents]);
                            const float* yg = reinterpret_cast<const float*>([by_g contents]);
                            const float* hp = reinterpret_cast<const float*>([bh_p contents]);
                            const float* hg = reinterpret_cast<const float*>([bh_g contents]);
                            float max_dy = 0.0f, max_dh = 0.0f, max_ay = 1e-6f;
                            for (uint32_t i = 0; i < M * D; ++i) {
                                max_dy = std::max(max_dy, std::fabs(yg[i] - yp[i]));
                                max_ay = std::max(max_ay, std::fabs(yp[i]));
                            }
                            for (uint32_t i = 0; i < M * HC * D; ++i) max_dh = std::max(max_dh, std::fabs(hg[i] - hp[i]));
                            EXPECT((max_dy < 3e-2f || max_dy / max_ay < 3e-3f) && (max_dh < 5e-2f || max_dh / max_ay < 4e-3f),
                                   "Grouped MoE vs Per-Slot (gs=%u,conc=%d,M=%u) dy=%.5f (rel=%.5f) dh=%.5f max|y|=%.2f",
                                   gs, conc, M, max_dy, max_dy / max_ay, max_dh, max_ay);

                            // Also test Metal 4 indirect dispatch bit-exact parity against Metal 3 grouped on M=16 & M=32!
                            if (m4_ok && (M == 16u || M == 32u)) {
                                std::vector<float> y_m3(yg, yg + M * D), h_m3(hg, hg + M * HC * D);
                                std::memset([by_g contents], 0, M * D * 4u);
                                std::memcpy([bh_g contents], h0.data(), M * HC * D * 4u);
                                m4.begin_frame();
                                id<MTLComputeCommandEncoder> enc4 = m4.begin_compute_encoder();
                                EXPECT(moe.encode_inject(enc4, mw, bx, by_g, bh_g, binj, M), "mtl4 grouped encode_inject failed M=%u", M);
                                m4.end_encoder_and_commit(false);
                                m4.wait_complete(true, false);
                                float dy4 = 0.0f, dh4 = 0.0f;
                                for (uint32_t i = 0; i < M * D; ++i) dy4 = std::max(dy4, std::fabs(yg[i] - y_m3[i]));
                                for (uint32_t i = 0; i < M * HC * D; ++i) dh4 = std::max(dh4, std::fabs(hg[i] - h_m3[i]));
                                EXPECT(dy4 < 1e-5f && dh4 < 1e-5f,
                                       "MTL4 vs MTL3 grouped MoE (gs=%u,conc=%d,M=%u) dy=%.6f dh=%.6f", gs, conc, M, dy4, dh4);
                            }
                            // Also verify non-inject encode() grouped path on M=24
                            if (M == 24u) {
                                std::memset([by_g contents], 0, M * D * 4u);
                                id<MTLCommandBuffer> cb = [q commandBuffer];
                                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                                moe.encode(enc, mw, bx, by_g, M);
                                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                                float dy_enc = 0.0f;
                                for (uint32_t i = 0; i < M * D; ++i) dy_enc = std::max(dy_enc, std::fabs(yg[i] - yp[i]));
                                EXPECT(dy_enc < 3e-2f, "Grouped MoE encode() M=24 (gs=%u,conc=%d) dy=%.5f", gs, conc, dy_enc);
                            }
                        }
                    }
                }
                mi::engine_rt().moe_batched.store(static_cast<int>(mi::MoeBatched::Grouped), std::memory_order_relaxed);
                m4.shutdown();

                // 12b: Stream-Split Q8_HC (M=4, 12, 16, 24, 32) and BF16_HC m32 (M=24, 32) via production q4m::HyperConn
                {
                    constexpr uint32_t D = 2048u, HC = 4u, R = 256u, K = HC * D, MAXM = 32u;
                    const float eps = 1e-6f;
                    auto mk_bf_vec = [&](size_t n, float lo, float hi) {
                        std::vector<uint16_t> v(n);
                        for (auto& x : v) x = bf16_from_f32(lo + (hi - lo) * ((next_u32() & 1023u) / 1023.0f));
                        return v;
                    };
                    std::vector<uint16_t> wn_u = mk_bf_vec(K, 0.5f, 1.5f);
                    std::vector<uint16_t> wd_u = mk_bf_vec(size_t(R + HC) * K, -0.08f, 0.08f);
                    std::vector<uint16_t> wu_u = mk_bf_vec(size_t(K) * R, -0.08f, 0.08f);
                    auto pack_q8_g16 = [&](const std::vector<uint16_t>& src, uint32_t rows, uint32_t cols) {
                        const uint32_t nb = cols / 256u;
                        std::vector<uint8_t> out(size_t(rows) * nb * 320u, 0u);
                        for (uint32_t r = 0; r < rows; ++r) {
                            for (uint32_t blk = 0; blk < nb; ++blk) {
                                uint8_t* dst = out.data() + (size_t(r) * nb + blk) * 320u;
                                for (uint32_t sg = 0; sg < 16u; ++sg) {
                                    float mn = 1e30f, mx = -1e30f;
                                    for (uint32_t j = 0; j < 16u; ++j) {
                                        const float v = f32_from_bf16(src[size_t(r) * cols + blk * 256u + sg * 16u + j]);
                                        mn = std::min(mn, v); mx = std::max(mx, v);
                                    }
                                    const float sc = (mx > mn) ? ((mx - mn) / 255.0f) : 1e-6f;
                                    const __fp16 sch = static_cast<__fp16>(sc), bih = static_cast<__fp16>(mn);
                                    const float scf = float(sch), bif = float(bih);
                                    std::memcpy(dst + 256u + sg * 4u, &sch, 2);
                                    std::memcpy(dst + 256u + sg * 4u + 2u, &bih, 2);
                                    for (uint32_t j = 0; j < 16u; ++j) {
                                        const float v = f32_from_bf16(src[size_t(r) * cols + blk * 256u + sg * 16u + j]);
                                        const long qv = std::clamp(std::lround((v - bif) / std::max(scf, 1e-8f)), 0l, 255l);
                                        dst[sg * 16u + j] = static_cast<uint8_t>(qv);
                                    }
                                }
                            }
                        }
                        return out;
                    };
                    std::vector<uint8_t> q8_dn = pack_q8_g16(wd_u, R + HC, K);
                    std::vector<uint8_t> q8_up = pack_q8_g16(wu_u, K, R);
                    id<MTLBuffer> bwn = [dev newBufferWithBytes:wn_u.data() length:wn_u.size() * 2u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bwd = [dev newBufferWithBytes:wd_u.data() length:wd_u.size() * 2u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bwu = [dev newBufferWithBytes:wu_u.data() length:wu_u.size() * 2u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bq8d = [dev newBufferWithBytes:q8_dn.data() length:q8_dn.size() options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bq8u = [dev newBufferWithBytes:q8_up.data() length:q8_up.size() options:MTLResourceStorageModeShared];

                    q4m::HyperConn hc;
                    q4m::Dims hd{};
                    hd.D = D; hd.HC = HC; hd.R = R; hd.eps = eps; hd.max_rows = 64u; hd.hc_bf16 = true;
                    hc.init(dev, hd);

                    id<MTLBuffer> bh   = [dev newBufferWithLength:MAXM * K * 4u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bx   = [dev newBufferWithLength:MAXM * D * 2u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> binj = [dev newBufferWithLength:MAXM * HC * 4u options:MTLResourceStorageModeShared];
                    std::vector<float> hf(MAXM * K);
                    for (auto& v : hf) v = -1.2f + 2.4f * ((next_u32() & 1023u) / 1023.0f);
                    std::memcpy([bh contents], hf.data(), hf.size() * 4u);

                    // CPU exact BF16 reference for all 32 rows
                    std::vector<float> x_ref(MAXM * D), inj_ref(MAXM * HC);
                    for (uint32_t m = 0; m < MAXM; ++m) {
                        std::vector<float> hn(K);
                        for (uint32_t s = 0; s < HC; ++s) {
                            double sq = 0.0;
                            for (uint32_t d = 0; d < D; ++d) { const double v = hf[m * K + s * D + d]; sq += v * v; }
                            const double ri = 1.0 / std::sqrt(sq / double(D) + double(eps));
                            for (uint32_t d = 0; d < D; ++d)
                                hn[s * D + d] = float(double(hf[m * K + s * D + d]) * ri * double(f32_from_bf16(wn_u[s * D + d])));
                        }
                        std::vector<float> a_v(R);
                        for (uint32_t r = 0; r < R + HC; ++r) {
                            double acc = 0.0;
                            for (uint32_t k = 0; k < K; ++k) acc += double(f32_from_bf16(wd_u[size_t(r) * K + k])) * double(hn[k]);
                            const double sc = acc / double(HC);
                            if (r < R) a_v[r] = float(silu_d(sc));
                            else       inj_ref[m * HC + (r - R)] = float(2.0 * sig_d(sc));
                        }
                        for (uint32_t d = 0; d < D; ++d) {
                            double sum = 0.0;
                            for (uint32_t s = 0; s < HC; ++s) {
                                double u = 0.0;
                                for (uint32_t r = 0; r < R; ++r) u += double(f32_from_bf16(wu_u[size_t(s * D + d) * R + r])) * double(a_v[r]);
                                sum += sig_d(u) * double(hn[s * D + d]);
                            }
                            x_ref[m * D + d] = float(sum / double(HC));
                        }
                    }

                    auto mk_hcw = [&](bool with_q8, bool comb) {
                        auto tv = [](id<MTLBuffer> buf, mi::DType dt, std::vector<int64_t> sh) {
                            mi::TensorView v; v.buffer = buf; v.dtype = dt; v.shape = std::move(sh); v.offset = 0u; return v;
                        };
                        q4m::HcWeights w;
                        w.norm = tv(bwn, mi::DType::BF16, {K});
                        w.down.w = tv(bwd, mi::DType::BF16, {int64_t(R + (comb ? HC : 0u)), K});
                        w.down.out = R + (comb ? HC : 0u); w.down.in = K; w.down.bits = 16u;
                        w.up.w = tv(bwu, mi::DType::BF16, {K, R});
                        w.up.out = K; w.up.in = R; w.up.bits = 16u;
                        if (with_q8) {
                            w.down.tile = tv(bq8d, mi::DType::U8, {int64_t(q8_dn.size())});
                            w.up.tile   = tv(bq8u, mi::DType::U8, {int64_t(q8_up.size())});
                        }
                        return w;
                    };
                    for (bool use_q8 : {true, false}) {
                        for (bool comb : {true, false}) {
                            q4m::HcWeights hw = mk_hcw(use_q8, comb);
                            for (uint32_t M : {4u, 12u, 16u, 24u, 32u}) {
                                std::memset([bx contents], 0, M * D * 2u);
                                std::memset([binj contents], 0, M * HC * 4u);
                                id<MTLCommandBuffer> cb = [q commandBuffer];
                                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                                if (comb) hc.encode_mix(enc, hw, bh, bx, binj, M);
                                else      hc.encode_final(enc, hw, bh, bx, M);
                                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                                const __fp16* xp = reinterpret_cast<const __fp16*>([bx contents]);
                                const float* ip = reinterpret_cast<const float*>([binj contents]);
                                float mex = 0.0f, mei = 0.0f;
                                for (uint32_t i = 0; i < M * D; ++i) mex = std::max(mex, std::fabs(float(xp[i]) - x_ref[i]));
                                if (comb) for (uint32_t i = 0; i < M * HC; ++i) mei = std::max(mei, std::fabs(ip[i] - inj_ref[i]));
                                EXPECT(mex < 2.5e-2f && mei < 2.5e-2f,
                                       "HC m32(q8=%d,comb=%d,M=%u) err x=%.5f inj=%.5f", use_q8 ? 1 : 0, comb ? 1 : 0, M, mex, mei);
                            }
                        }
                    }
                }

                // 12c: Q8_g32 (tfc_head_q8_mma32_max[_a2]) & Q4_g32 (tfc_head_mma32_max) LM Head at M=17, 24, 32
                {
                    constexpr uint32_t N = 135u, K = 256u, MAXM = 32u;
                    struct ArgOut { uint32_t idx; float val; };
                    const uint32_t ntg = (N + 15u) / 16u;
                    id<MTLBuffer> bx = [dev newBufferWithLength:MAXM * K * 2u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> by = [dev newBufferWithLength:MAXM * N * 4u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bp = [dev newBufferWithLength:MAXM * ntg * sizeof(ArgOut) options:MTLResourceStorageModeShared];
                    __fp16* xp = reinterpret_cast<__fp16*>([bx contents]);
                    std::vector<float> xf(MAXM * K);
                    for (uint32_t i = 0; i < MAXM * K; ++i) { xp[i] = static_cast<__fp16>(-0.5f + ((next_u32() & 1023u) / 1023.0f)); xf[i] = float(xp[i]); }

                    // Q8_g32 mma32 (aligned16 + a2)
                    {
                        const uint32_t kw = K >> 2u, kg = K >> 5u;
                        std::vector<uint32_t> w(N * kw); std::vector<uint16_t> s(N * kg), b(N * kg);
                        for (auto& v : w) v = next_u32();
                        for (size_t i = 0; i < s.size(); ++i) {
                            s[i] = bf16_from_f32(0.0005f + 0.003f * ((next_u32() & 255u) / 255.0f));
                            b[i] = bf16_from_f32(-0.4f + 0.8f * ((next_u32() & 255u) / 255.0f));
                        }
                        id<MTLBuffer> bw = [dev newBufferWithBytes:w.data() length:w.size() * 4u options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bw_a2 = [dev newBufferWithLength:w.size() * 4u + 2u options:MTLResourceStorageModeShared];
                        std::memcpy(reinterpret_cast<uint8_t*>([bw_a2 contents]) + 2u, w.data(), w.size() * 4u);
                        id<MTLBuffer> bs = [dev newBufferWithBytes:s.data() length:s.size() * 2u options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bb = [dev newBufferWithBytes:b.data() length:b.size() * 2u options:MTLResourceStorageModeShared];
                        auto dot8 = [&](const float* x, uint32_t row) {
                            double acc = 0.0;
                            for (uint32_t g = 0; g < kg; ++g) {
                                const double sc = f32_from_bf16(s[row * kg + g]), bi = f32_from_bf16(b[row * kg + g]);
                                for (uint32_t wi = 0; wi < 8u; ++wi) {
                                    const uint32_t wd = w[row * kw + g * 8u + wi];
                                    for (uint32_t c = 0; c < 4u; ++c) acc += (double((wd >> (8u * c)) & 0xFFu) * sc + bi) * double(x[g * 32u + wi * 4u + c]);
                                }
                            }
                            return acc;
                        };
                        id<MTLComputePipelineState> p32 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                            dev, "test_tfc_m32", head_lib, "tfc_head_q8_mma32_max",
                            {{mi::fc::FC_DIM_N, N}, {mi::fc::FC_DIM_K, K}, {mi::fc::FC_GROUP_SIZE, 32u}},
                            {{mi::fc::FC_ALIGNED16, true}});
                        id<MTLComputePipelineState> p32_a2 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                            dev, "test_tfc_m32_a2", head_lib, "tfc_head_q8_mma32_max_a2",
                            {{mi::fc::FC_DIM_N, N}, {mi::fc::FC_DIM_K, K}, {mi::fc::FC_GROUP_SIZE, 32u}},
                            {{mi::fc::FC_ALIGNED16, false}});
                        EXPECT(p32 != nil && p32_a2 != nil, "failed tfc_head_q8_mma32_max[_a2]");
                        for (uint32_t M : {17u, 24u, 32u}) {
                            for (int tier = 0; tier < 2; ++tier) {
                                QmmP qp{M, N, K, 0u};
                                id<MTLCommandBuffer> cb = [q commandBuffer];
                                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                                [enc setComputePipelineState:(tier == 0 ? p32 : p32_a2)];
                                [enc setBuffer:(tier == 0 ? bw : bw_a2) offset:(tier == 0 ? 0u : 2u) atIndex:0];
                                [enc setBuffer:bs offset:0 atIndex:1]; [enc setBuffer:bb offset:0 atIndex:2];
                                [enc setBuffer:bx offset:0 atIndex:3]; [enc setBuffer:by offset:0 atIndex:4];
                                [enc setBuffer:bp offset:0 atIndex:5]; [enc setBytes:&qp length:sizeof(qp) atIndex:6];
                                [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                                const float* yp = reinterpret_cast<const float*>([by contents]);
                                const ArgOut* pp = reinterpret_cast<const ArgOut*>([bp contents]);
                                float me = 0.0f;
                                for (uint32_t r = 0; r < M; ++r) {
                                    for (uint32_t tg = 0; tg < ntg; ++tg) {
                                        float bv = -1e30f; uint32_t bi = 0;
                                        for (uint32_t l = 0; l < 16u && tg * 16u + l < N; ++l) {
                                            const uint32_t gn = tg * 16u + l;
                                            me = std::max(me, std::fabs(yp[r * N + gn] - float(dot8(xf.data() + r * K, gn))));
                                            if (yp[r * N + gn] > bv) { bv = yp[r * N + gn]; bi = gn; }
                                        }
                                        const ArgOut& ao = pp[r * ntg + tg];
                                        EXPECT(ao.idx == bi && std::fabs(ao.val - bv) < 1e-5f,
                                               "q8_mma32(t=%d) argmax mismatch M=%u r=%u tg=%u", tier, M, r, tg);
                                    }
                                }
                                EXPECT(me < 1.5e-2f, "q8_mma32(t=%d) M=%u max_err=%.5f", tier, M, me);
                            }
                        }
                    }

                    // Q4_g32 mma32
                    {
                        const uint32_t kw = K >> 3u, kg = K >> 5u;
                        std::vector<uint32_t> w(N * kw); std::vector<uint16_t> s(N * kg), b(N * kg);
                        for (auto& v : w) v = next_u32();
                        for (size_t i = 0; i < s.size(); ++i) {
                            s[i] = bf16_from_f32(0.01f + 0.03f * ((next_u32() & 255u) / 255.0f));
                            b[i] = bf16_from_f32(-0.2f + 0.4f * ((next_u32() & 255u) / 255.0f));
                        }
                        id<MTLBuffer> bw = [dev newBufferWithBytes:w.data() length:w.size() * 4u options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bs = [dev newBufferWithBytes:s.data() length:s.size() * 2u options:MTLResourceStorageModeShared];
                        id<MTLBuffer> bb = [dev newBufferWithBytes:b.data() length:b.size() * 2u options:MTLResourceStorageModeShared];
                        auto dot4 = [&](const float* x, uint32_t row) {
                            double acc = 0.0;
                            for (uint32_t g = 0; g < kg; ++g) {
                                const double sc = f32_from_bf16(s[row * kg + g]), bi = f32_from_bf16(b[row * kg + g]);
                                for (uint32_t wi = 0; wi < 4u; ++wi) {
                                    const uint32_t wd = w[row * kw + g * 4u + wi];
                                    for (uint32_t nb = 0; nb < 8u; ++nb)
                                        acc += (double((wd >> (4u * nb)) & 0xFu) * sc + bi) * double(x[g * 32u + wi * 8u + nb]);
                                }
                            }
                            return acc;
                        };
                        id<MTLComputePipelineState> p32 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                            dev, "test_tfc_m32", head_lib, "tfc_head_mma32_max",
                            {{mi::fc::FC_DIM_N, N}, {mi::fc::FC_DIM_K, K}, {mi::fc::FC_GROUP_SIZE, 32u}},
                            {{mi::fc::FC_ALIGNED16, true}});
                        EXPECT(p32 != nil, "failed tfc_head_mma32_max");
                        for (uint32_t M : {17u, 24u, 32u}) {
                            QmmP qp{M, N, K, 0u};
                            id<MTLCommandBuffer> cb = [q commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                            [enc setComputePipelineState:p32];
                            [enc setBuffer:bw offset:0 atIndex:0]; [enc setBuffer:bs offset:0 atIndex:1];
                            [enc setBuffer:bb offset:0 atIndex:2]; [enc setBuffer:bx offset:0 atIndex:3];
                            [enc setBuffer:by offset:0 atIndex:4]; [enc setBuffer:bp offset:0 atIndex:5];
                            [enc setBytes:&qp length:sizeof(qp) atIndex:6];
                            [enc dispatchThreadgroups:MTLSizeMake(ntg, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                            const float* yp = reinterpret_cast<const float*>([by contents]);
                            const ArgOut* pp = reinterpret_cast<const ArgOut*>([bp contents]);
                            float me = 0.0f;
                            for (uint32_t r = 0; r < M; ++r) {
                                for (uint32_t tg = 0; tg < ntg; ++tg) {
                                    float bv = -1e30f; uint32_t bi = 0;
                                    for (uint32_t l = 0; l < 16u && tg * 16u + l < N; ++l) {
                                        const uint32_t gn = tg * 16u + l;
                                        me = std::max(me, std::fabs(yp[r * N + gn] - float(dot4(xf.data() + r * K, gn))));
                                        if (yp[r * N + gn] > bv) { bv = yp[r * N + gn]; bi = gn; }
                                    }
                                    const ArgOut& ao = pp[r * ntg + tg];
                                    EXPECT(ao.idx == bi && std::fabs(ao.val - bv) < 1e-5f,
                                           "q4_mma32 argmax mismatch M=%u r=%u tg=%u", M, r, tg);
                                }
                            }
                            EXPECT(me < 1.5e-2f, "q4_mma32 M=%u max_err=%.5f", M, me);
                        }
                    }
                }

                // 12d: tfc_q4d_out_inj_t320_m8_tn1 multi-tile (tgid.y > 0) regression at M=12, 24
                {
                    constexpr uint32_t N = 128u, K = 256u, HC = 4u, MAXM = 24u;
                    const uint32_t kw = K >> 3u, kg = K >> 5u;
                    std::vector<uint32_t> w(N * kw); std::vector<uint16_t> s(N * kg), b(N * kg);
                    for (auto& v : w) v = next_u32();
                    for (size_t i = 0; i < s.size(); ++i) {
                        s[i] = bf16_from_f32(0.01f + 0.02f * ((next_u32() & 255u) / 255.0f));
                        b[i] = bf16_from_f32(-0.15f + 0.30f * ((next_u32() & 255u) / 255.0f));
                    }
                    const size_t tsz = mi::TileQ4Cache::tile_nbytes(N, K, mi::TileKind::TILE320);
                    id<MTLBuffer> bt = [dev newBufferWithLength:tsz options:MTLResourceStorageModeShared];
                    mi::TileQ4Cache::repack_tile320(reinterpret_cast<const uint8_t*>(w.data()),
                                                    reinterpret_cast<const uint8_t*>(s.data()),
                                                    reinterpret_cast<const uint8_t*>(b.data()),
                                                    N, K, reinterpret_cast<uint8_t*>([bt contents]));
                    id<MTLBuffer> bx = [dev newBufferWithLength:MAXM * K * 2u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> by = [dev newBufferWithLength:MAXM * N * 4u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> bh = [dev newBufferWithLength:MAXM * HC * N * 4u options:MTLResourceStorageModeShared];
                    id<MTLBuffer> binj = [dev newBufferWithLength:MAXM * HC * 4u options:MTLResourceStorageModeShared];
                    __fp16* xp = reinterpret_cast<__fp16*>([bx contents]);
                    std::vector<float> xf(MAXM * K), h0(MAXM * HC * N), inj(MAXM * HC);
                    for (uint32_t i = 0; i < MAXM * K; ++i) { xp[i] = static_cast<__fp16>(-0.5f + ((next_u32() & 1023u) / 1023.0f)); xf[i] = float(xp[i]); }
                    for (auto& v : h0) v = -0.5f + ((next_u32() & 1023u) / 1023.0f);
                    for (auto& v : inj) v = 0.2f + 1.0f * ((next_u32() & 255u) / 255.0f);
                    std::memcpy([binj contents], inj.data(), inj.size() * 4u);
                    id<MTLComputePipelineState> pm8 = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_fc_cached(
                        dev, "test_tfc_m32", q4dec_lib, "tfc_q4d_out_inj_t320_m8_tn1",
                        {{mi::fc::FC_DIM_N, N}, {mi::fc::FC_DIM_K, K}, {mi::fc::FC_HC_BRANCHES, HC}}, {});
                    EXPECT(pm8 != nil, "failed tfc_q4d_out_inj_t320_m8_tn1");
                    for (uint32_t M : {12u, 24u}) {
                        std::memcpy([bh contents], h0.data(), M * HC * N * 4u);
                        QmmP qp{M, N, K, 0u};
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pm8];
                        [enc setBuffer:bt offset:0 atIndex:0]; [enc setBuffer:bx offset:0 atIndex:1];
                        [enc setBuffer:by offset:0 atIndex:2]; [enc setBuffer:bh offset:0 atIndex:3];
                        [enc setBuffer:binj offset:0 atIndex:4]; [enc setBytes:&qp length:sizeof(qp) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(N / 8u, (M + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        const float* yp = reinterpret_cast<const float*>([by contents]);
                        const float* hp = reinterpret_cast<const float*>([bh contents]);
                        float mey = 0.0f, meh = 0.0f;
                        for (uint32_t r = 0; r < M; ++r) {
                            for (uint32_t o = 0; o < N; ++o) {
                                double acc = 0.0;
                                for (uint32_t g = 0; g < kg; ++g) {
                                    const double sc = f32_from_bf16(s[o * kg + g]), bi = f32_from_bf16(b[o * kg + g]);
                                    for (uint32_t wi = 0; wi < 4u; ++wi) {
                                        const uint32_t wd = w[o * kw + g * 4u + wi];
                                        for (uint32_t nb = 0; nb < 8u; ++nb)
                                            acc += (double((wd >> (4u * nb)) & 0xFu) * sc + bi) * double(xf[r * K + g * 32u + wi * 8u + nb]);
                                    }
                                }
                                mey = std::max(mey, std::fabs(yp[r * N + o] - float(acc)));
                                for (uint32_t st = 0; st < HC; ++st) {
                                    const size_t ho = (size_t(r) * HC + st) * N + o;
                                    meh = std::max(meh, std::fabs(hp[ho] - (h0[ho] + float(acc) * inj[r * HC + st])));
                                }
                            }
                        }
                        EXPECT(mey < 1.5e-2f && meh < 2e-2f, "t320_out_inj_m8 M=%u err y=%.5f h=%.5f", M, mey, meh);
                    }
                }
                std::printf("test_tfc_shaders: Wave 1 Grouped MoE (M=4..32, MTL3/MTL4), Stream-Split Q8/BF16 HC (M=4..32), Q8/Q4 Head (M=17..32) parity OK\n");
            }
        }

        return (g_fails == 0) ? 0 : 1;
    }
}
