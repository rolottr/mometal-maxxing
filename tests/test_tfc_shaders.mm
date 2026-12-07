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

#include <cstdio>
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
        for (const char* name : kMetallibs) {
            id<MTLLibrary> lib = (id<MTLLibrary>)mi::MetalContext::load_embedded_library(dev, name);
            EXPECT(lib != nil, "failed to load embedded metallib %s", name);
            if (std::string(name) == "tfc_linear_m30.metallib") lin_lib = lib;
            if (std::string(name) == "tfc_q4dec_m30.metallib") q4dec_lib = lib;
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
            for (const char* fn : {"tfc_lin_rms_apply", "tfc_copy_f32", "tfc_proj_edit", "tfc_vcompact_clear", "tfc_vcompact_scan"}) {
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

        return (g_fails == 0) ? 0 : 1;
    }
}
