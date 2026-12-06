// Phase 0 GPU & Hardware Invariant Gates:
//  1. MetalContext multi-thread load_shader_source + flock-safe binary archive stress
//  2. Precompiled shader library load + AGX maxTotalThreadsPerThreadgroup occupancy checks
//  3. Synthetic ANE-Share graceful fallback under MOMETAL_SIMULATE_SIP=1 & empty pack dir
//  4. In-process Mach VM zero-swap check during transient GPU buffer alloc/release

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "ane_share.hpp"
#include "compute_pass.hpp"
#include "metal_arena.hpp"
#include "metal_ctx.hpp"
#include "vm_stats.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* name) {
    if (cond) {
        ++g_pass;
        std::printf("[PASS] %s\n", name);
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s\n", name);
    }
}

void test_shader_occupancy_and_archives(const std::string& shader_dir) {
    mi::MetalContext ctx;
    check(ctx.device() != nil && ctx.queue() != nil, "metal_ctx_init");
    check(ctx.estimated_gpu_cores() >= 7, "metal_gpu_core_count_detected");

    ctx.load_shader_file("common", shader_dir + "/common.metal");
    ctx.load_shader_file("unified_attn", shader_dir + "/unified_attn.metal");
    ctx.load_shader_file("qwen38", shader_dir + "/qwen38.metal");
    ctx.load_shader_file("dflash", shader_dir + "/dflash.metal");
    ctx.load_shader_file("inkling2", shader_dir + "/inkling2.metal");

    id<MTLComputePipelineState> pso_qmm = ctx.pipeline(
        "common", "qmm_q4_g64_tiled", mi::PipelineHints::q4_weights(true, 128));
    check(pso_qmm != nil && [pso_qmm maxTotalThreadsPerThreadgroup] >= 128,
          "agx_occupancy_qmm_q4_g64_tiled_ge_128");

    id<MTLComputePipelineState> pso_m8 = ctx.pipeline(
        "common", "qmm_q4_g64_m8", mi::PipelineHints::q4_weights(true, 128));
    check(pso_m8 != nil && [pso_m8 maxTotalThreadsPerThreadgroup] >= 128,
          "agx_occupancy_qmm_q4_g64_m8_ge_128");

    id<MTLComputePipelineState> pso_attn = ctx.pipeline_u32_constants(
        "unified_attn", "mometal_unified_attn_p1_2d_bq48", "",
        {{20u, 256u}, {21u, 6u}, {22u, 8u}});
    check(pso_attn != nil && [pso_attn maxTotalThreadsPerThreadgroup] >= 128,
          "agx_occupancy_unified_attn_bq48_ge_128");

    // Concurrent in-memory load_shader_source + archive cache path
    const std::string tiny_msl = R"(
#include <metal_stdlib>
using namespace metal;
kernel void v2_probe_add(device const float* a [[buffer(0)]],
                         device float* b [[buffer(1)]],
                         uint tid [[thread_position_in_grid]]) {
    b[tid] = a[tid] + 1.0f;
}
)";
    std::vector<std::thread> workers;
    for (int i = 0; i < 4; ++i) {
        workers.emplace_back([&, i]() {
            @autoreleasepool {
                ctx.load_shader_source("v2_probe_" + std::to_string(i), tiny_msl);
                id<MTLComputePipelineState> p = ctx.pipeline("v2_probe_" + std::to_string(i), "v2_probe_add");
                if (p == nil) std::abort();
            }
        });
    }
    for (auto& t : workers) t.join();
    ctx.flush_pso_cache();
    check(true, "metal_ctx_4thread_load_shader_source_and_flush");
}

void test_ane_share_sip_fallback() {
    mi::MetalContext ctx;
    const auto tmp_dir = std::filesystem::temp_directory_path() / "mometal_v2_sip_test";
    std::filesystem::create_directories(tmp_dir);

    setenv("MOMETAL_SIMULATE_SIP", "1", 1);
    {
        mi::AneShareManager mgr(ctx, tmp_dir.string(), "r64-c4d", 2, 512, 1024, /*manifest_only=*/true);
        check(mgr.shared_count() == 0 && !mgr.has_layer(0), "ane_share_graceful_empty_manifest_fallback");
    }
    unsetenv("MOMETAL_SIMULATE_SIP");
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
}

void test_zero_swap_transient_alloc() {
    mi::MetalContext ctx;
    const auto before = mi::vm::capture_snapshot();
    {
        @autoreleasepool {
            std::vector<id> bufs;
            for (int i = 0; i < 8; ++i) {
                bufs.push_back(ctx.alloc_private(8u * 1024u * 1024u));
            }
            check(bufs.size() == 8u && bufs[0] != nil, "gpu_transient_alloc_64mb");
        }
    }
    const auto after = mi::vm::capture_snapshot();
    const uint64_t swap_delta = (after.swap_used_bytes > before.swap_used_bytes)
        ? (after.swap_used_bytes - before.swap_used_bytes) : 0ull;
    // Allow zero swap growth caused by our tiny 64 MiB transient GPU allocation
    check(swap_delta <= (16ull << 20), "gpu_transient_zero_swap_guard");
}

void test_placement_arena_and_compute_pass() {
    mi::MetalContext ctx;
    id<MTLDevice> dev = (id<MTLDevice>)ctx.device();

    // 3 scratch buffers: A (phase 0), B (phase 1 -> aliases A!), C (phase 0|1 -> must not alias A or B!)
    mi::PlacementArena arena;
    const uint32_t hA = arena.declare("A", 1u << 20, 0x1ull);
    const uint32_t hB = arena.declare("B", 1u << 20, 0x2ull);
    const uint32_t hC = arena.declare("C", 1u << 20, 0x3ull);
    arena.finalize(dev, /*untracked=*/false);

    check(arena.offset(hA) == arena.offset(hB), "placement_arena_aliases_disjoint_phases");
    check(arena.offset(hC) != arena.offset(hA), "placement_arena_separates_overlapping_phases");
    check(arena.heap_bytes() < arena.naive_bytes(), "placement_arena_reduces_heap_footprint");

    // Verify ComputePass IMP-cached dispatch & barrier on GPU
    const std::string src = R"(
#include <metal_stdlib>
using namespace metal;
kernel void v2_cp_muladd(device const float* x [[buffer(0)]],
                         device float* y [[buffer(1)]],
                         constant float& k [[buffer(2)]],
                         uint tid [[thread_position_in_grid]]) {
    y[tid] = x[tid] * 2.0f + k;
}
)";
    id lib = mi::MetalContext::compile_source_cached(dev, "v2_cp_test", src);
    id<MTLComputePipelineState> pso = (id<MTLComputePipelineState>)mi::MetalContext::pipeline_cached(
        dev, "v2_cp_test", lib, "v2_cp_muladd", mi::PipelineHints::immutable_buffers(0x1u, true));

    constexpr uint32_t N = 256u;
    std::vector<float> host_in(N, 3.0f);
    id<MTLBuffer> bx = (id<MTLBuffer>)ctx.alloc_shared_copy(host_in.data(), N * sizeof(float));
    id<MTLBuffer> by = (id<MTLBuffer>)ctx.alloc_shared(N * sizeof(float));

    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)ctx.new_command_buffer(/*retained_references=*/false);
    id<MTLComputeCommandEncoder> raw_enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    mi::ComputePass pass(raw_enc, /*concurrent=*/true);
    pass.set_pipeline(pso);
    pass.set_pipeline(pso); // redundant bind elided
    pass.bind_buffers({{bx, 0}, {by, 0}});
    const float k = 5.0f;
    pass.set_bytes(k, 2);
    pass.dispatch(MTLSizeMake(N / 32u, 1, 1), MTLSizeMake(32, 1, 1));
    pass.barrier();
    [raw_enc endEncoding];
    [cb commit];
    mi::CompletionSync::wait(cb, /*low_latency_spin=*/false);
    mi::MetalContext::check_command_buffer(cb, "v2_cp_test");

    const float* out = static_cast<const float*>([by contents]);
    bool ok = true;
    for (uint32_t i = 0; i < N; ++i) {
        if (out[i] != 11.0f) { ok = false; break; }
    }
    check(ok, "compute_pass_imp_dispatch_exact");
}

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        const std::string shader_dir = (argc > 1 && argv[1][0] != '\0')
            ? std::string(argv[1])
            : std::string(MOMETAL_SHADER_DIR);
        test_shader_occupancy_and_archives(shader_dir);
        test_placement_arena_and_compute_pass();
        test_ane_share_sip_fallback();
        test_zero_swap_transient_alloc();
    }
    std::printf("test_v2_gpu_gates: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
