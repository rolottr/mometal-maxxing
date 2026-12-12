// bench/bw_probe.mm
// Ground-truth M4 Max hardware probe:
//  1. Sustained DRAM read and read+write bandwidth (cold, >512 MiB working set)
//  2. simdgroup_bfloat8x8 & simdgroup_half8x8 availability + sustained GEMM TFLOP/s
//  3. Cold-DRAM Q4 (group_size=32, affine) compute-bound crossover across M*B in {1,2,4,8,16,32,64,128}
//     for Qwen4 dense (2048x2048) and MoE expert (512x2048) shapes.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

static NSString *const kCommonMSL = @R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// 1. Sustained DRAM Read Bandwidth: each thread reads 16 float4 (256 B) coalesced
kernel void bw_read_f4(
    device const float4 *src [[buffer(0)]],
    device float4 *sink [[buffer(1)]],
    constant uint &n_vec4 [[buffer(2)]],
    uint tid [[thread_position_in_grid]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint grid_size [[threads_per_grid]])
{
    float4 acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    uint stride = grid_size;
    uint idx = tid;
    for (uint i = 0; i < 16; ++i) {
        if (idx < n_vec4) {
            float4 v = src[idx];
            if ((i & 3) == 0) acc0 += v;
            else if ((i & 3) == 1) acc1 += v;
            else if ((i & 3) == 2) acc2 += v;
            else acc3 += v;
        }
        idx += stride;
    }
    float4 tot = (acc0 + acc1) + (acc2 + acc3);
    tot = simd_sum(tot);
    if (lid == 0) {
        sink[tgid] = tot;
    }
}

// 2. Sustained DRAM Read+Write Copy Bandwidth (models GDN FP32 double-buffered R+W)
kernel void bw_copy_f4(
    device const float4 *src [[buffer(0)]],
    device float4 *dst [[buffer(1)]],
    constant uint &n_vec4 [[buffer(2)]],
    uint tid [[thread_position_in_grid]],
    uint grid_size [[threads_per_grid]])
{
    uint idx = tid;
    for (uint i = 0; i < 8; ++i) {
        if (idx < n_vec4) {
            dst[idx] = src[idx];
        }
        idx += grid_size;
    }
}

// 3. Tiled FP16 -> FP32 simdgroup GEMM: C[M, N] = A[M, K] * B[K, N]
// Block 64x64, K_TILE=32, 4 simdgroups (128 threads), each simdgroup computes 32x32 (4x4 of 8x8)
kernel void gemm_fp16_64x64(
    device const half *A [[buffer(0)]],
    device const half *B [[buffer(1)]],
    device float *C [[buffer(2)]],
    constant uint3 &dims [[buffer(3)]], // M, N, K
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lid [[thread_index_in_threadgroup]])
{
    const uint M = dims.x, N = dims.y, K = dims.z;
    const uint row0 = tgid.y * 64;
    const uint col0 = tgid.x * 64;

    threadgroup half As[64][40];
    threadgroup half Bs[32][72];

    const uint sg_r = (simd_id >> 1) * 32;
    const uint sg_c = (simd_id & 1) * 32;

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0; k0 < K; k0 += 32) {
        // Load As[64][32]: 128 threads, 16 halfs (4 half4) per thread
        #pragma unroll
        for (uint p = 0; p < 4; ++p) {
            uint linear = lid + p * 128; // 0..511 (each is a half4 -> 2048 halfs)
            uint r = linear >> 3;        // 0..63
            uint c = (linear & 7) << 2;  // 0,4..28
            half4 v = *(device const half4 *)(A + (row0 + r) * K + (k0 + c));
            *(threadgroup half4 *)(&As[r][c]) = v;
        }
        // Load Bs[32][64]: 128 threads, 16 halfs (4 half4) per thread
        #pragma unroll
        for (uint p = 0; p < 4; ++p) {
            uint linear = lid + p * 128; // 0..511
            uint r = linear >> 4;        // 0..31
            uint c = (linear & 15) << 2; // 0,4..60
            half4 v = *(device const half4 *)(B + (k0 + r) * N + (col0 + c));
            *(threadgroup half4 *)(&Bs[r][c]) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 a_frag[4];
            simdgroup_half8x8 b_frag[4];
            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                simdgroup_load(a_frag[i], &As[sg_r + i * 8][kk], 40);
            }
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                simdgroup_load(b_frag[j], &Bs[kk][sg_c + j * 8], 72);
            }
            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], a_frag[i], b_frag[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            simdgroup_store(acc[i][j], C + (row0 + sg_r + i * 8) * N + (col0 + sg_c + j * 8), N);
        }
    }
}

// 4a. Cold-DRAM Q4 affine g32 multi-row GEMV/narrow-GEMM (R_TILE = 1..8 rows per pass)
// Layout:
//   W_q4: [L, N, K/8] uint32 (8 x 4-bit nibbles per uint32)
//   S_q4: [L, N, K/32] half2 (scale, bias)
//   X:    [R, K] half
//   Y:    [R, N] half
// Each simdgroup (32 lanes) computes 1 output row n across up to 8 input rows R_sub.
// K must be a multiple of 256 (32 lanes * 8 nibbles).
template <uint R_SUB>
inline void q4_g32_multirow_impl(
    device const uint32_t *W,
    device const half2 *SB,
    device const half *X,
    device half *Y,
    uint N, uint K, uint R, uint layer_idx,
    uint n, uint r0, uint lane)
{
    if (n >= N) return;
    const uint k_words = K >> 3;
    const uint k_groups = K >> 5;
    device const uint32_t *w_row = W + ((ulong)layer_idx * N + n) * k_words;
    device const half2 *sb_row = SB + ((ulong)layer_idx * N + n) * k_groups;

    float acc[R_SUB];
    #pragma unroll
    for (uint r = 0; r < R_SUB; ++r) acc[r] = 0.0f;

    // Each lane handles 1 uint32 (8 weights) per iteration -> 32 lanes = 256 weights = 8 groups of 32
    // Group index for lane l within the 256-wide chunk is (l >> 2) (every 4 lanes share 1 group of 32).
    const uint g_in_chunk = lane >> 2;
    const uint k_off_in_chunk = lane << 3;

    for (uint k0 = 0; k0 < K; k0 += 256) {
        uint32_t packed = w_row[(k0 >> 3) + lane];
        half2 sb = sb_row[(k0 >> 5) + g_in_chunk];
        float sc = float(sb.x);
        float bi = float(sb.y);

        float w0 = float(packed & 0xFu) * sc + bi;
        float w1 = float((packed >> 4) & 0xFu) * sc + bi;
        float w2 = float((packed >> 8) & 0xFu) * sc + bi;
        float w3 = float((packed >> 12) & 0xFu) * sc + bi;
        float w4 = float((packed >> 16) & 0xFu) * sc + bi;
        float w5 = float((packed >> 20) & 0xFu) * sc + bi;
        float w6 = float((packed >> 24) & 0xFu) * sc + bi;
        float w7 = float((packed >> 28) & 0xFu) * sc + bi;

        uint xk = k0 + k_off_in_chunk;
        #pragma unroll
        for (uint r = 0; r < R_SUB; ++r) {
            if (r0 + r < R) {
                device const half4 *xp = (device const half4 *)(X + (r0 + r) * K + xk);
                float4 x0 = float4(xp[0]);
                float4 x1 = float4(xp[1]);
                acc[r] += x0.x * w0 + x0.y * w1 + x0.z * w2 + x0.w * w3
                        + x1.x * w4 + x1.y * w5 + x1.z * w6 + x1.w * w7;
            }
        }
    }

    #pragma unroll
    for (uint r = 0; r < R_SUB; ++r) {
        float s = simd_sum(acc[r]);
        if (lane == 0 && (r0 + r) < R) {
            Y[(r0 + r) * N + n] = half(s);
        }
    }
}

kernel void q4_g32_mr1(device const uint32_t *W [[buffer(0)]], device const half2 *SB [[buffer(1)]],
    device const half *X [[buffer(2)]], device half *Y [[buffer(3)]], constant uint4 &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    q4_g32_multirow_impl<1>(W, SB, X, Y, p.x, p.y, p.z, p.w, tgid.x * 4 + sg, tgid.y, lane);
}
kernel void q4_g32_mr2(device const uint32_t *W [[buffer(0)]], device const half2 *SB [[buffer(1)]],
    device const half *X [[buffer(2)]], device half *Y [[buffer(3)]], constant uint4 &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    q4_g32_multirow_impl<2>(W, SB, X, Y, p.x, p.y, p.z, p.w, tgid.x * 4 + sg, tgid.y * 2, lane);
}
kernel void q4_g32_mr4(device const uint32_t *W [[buffer(0)]], device const half2 *SB [[buffer(1)]],
    device const half *X [[buffer(2)]], device half *Y [[buffer(3)]], constant uint4 &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    q4_g32_multirow_impl<4>(W, SB, X, Y, p.x, p.y, p.z, p.w, tgid.x * 4 + sg, tgid.y * 4, lane);
}
kernel void q4_g32_mr8(device const uint32_t *W [[buffer(0)]], device const half2 *SB [[buffer(1)]],
    device const half *X [[buffer(2)]], device half *Y [[buffer(3)]], constant uint4 &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    q4_g32_multirow_impl<8>(W, SB, X, Y, p.x, p.y, p.z, p.w, tgid.x * 4 + sg, tgid.y * 8, lane);
}

// 4b. Tiled Q4 affine g32 simdgroup GEMM for R >= 16: Y[R, N] = X[R, K] * dequant(W[N, K])^T
// Block: R_BLK=32, N_BLK=32, K_BLK=32, 4 simdgroups (128 threads), each sg computes 16x16 (2x2 of 8x8).
kernel void q4_g32_sg_gemm_32x32(
    device const uint32_t *W [[buffer(0)]],
    device const half2 *SB [[buffer(1)]],
    device const half *X [[buffer(2)]],
    device half *Y [[buffer(3)]],
    constant uint4 &p [[buffer(4)]], // N, K, R, layer_idx
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lid [[thread_index_in_threadgroup]])
{
    const uint N = p.x, K = p.y, R = p.z, layer_idx = p.w;
    const uint r0 = tgid.y * 32;
    const uint n0 = tgid.x * 32;
    const uint k_words = K >> 3;
    const uint k_groups = K >> 5;

    threadgroup half Xs[32][40];   // [R_BLK][K_BLK]
    threadgroup half Ws[32][40];   // [K_BLK][N_BLK] transposed during dequant!

    const uint sg_r = (sg >> 1) * 16;
    const uint sg_n = (sg & 1) * 16;

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0; k0 < K; k0 += 32) {
        // Load Xs[32][32]: 128 threads -> 8 halfs (2 half4) per thread
        #pragma unroll
        for (uint pass = 0; pass < 2; ++pass) {
            uint idx = lid + pass * 128; // 0..255
            uint rr = idx >> 3;          // 0..31
            uint kk = (idx & 7) << 2;    // 0,4..28
            half4 v = (r0 + rr < R) ? *(device const half4 *)(X + (r0 + rr) * K + k0 + kk) : half4(0);
            *(threadgroup half4 *)(&Xs[rr][kk]) = v;
        }
        // Dequant W[n0..n0+31, k0..k0+31] into Ws[32][32] (indexed [kk][nn]):
        // 32 rows * 4 uint32 = 128 uint32 -> exact 1 uint32 per thread!
        uint nn = lid >> 2;              // 0..31
        uint kw = lid & 3;               // 0..3 (8 nibbles each -> 32 weights)
        uint32_t packed = W[(((ulong)layer_idx * N + (n0 + nn)) * k_words) + (k0 >> 3) + kw];
        half2 sb = SB[(((ulong)layer_idx * N + (n0 + nn)) * k_groups) + (k0 >> 5)];
        half sc = sb.x, bi = sb.y;
        uint kk0 = kw << 3;
        #pragma unroll
        for (uint b = 0; b < 8; ++b) {
            half wv = half((packed >> (b * 4)) & 0xFu) * sc + bi;
            Ws[kk0 + b][nn] = wv;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &Xs[sg_r + 0][kk], 40);
            simdgroup_load(a1, &Xs[sg_r + 8][kk], 40);
            simdgroup_load(b0, &Ws[kk][sg_n + 0], 40);
            simdgroup_load(b1, &Ws[kk][sg_n + 8], 40);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store via threadgroup scratch to handle half conversion cleanly
    threadgroup float OutScratch[32][32];
    simdgroup_store(acc[0][0], &OutScratch[sg_r + 0][sg_n + 0], 32);
    simdgroup_store(acc[0][1], &OutScratch[sg_r + 0][sg_n + 8], 32);
    simdgroup_store(acc[1][0], &OutScratch[sg_r + 8][sg_n + 0], 32);
    simdgroup_store(acc[1][1], &OutScratch[sg_r + 8][sg_n + 8], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0; pass < 8; ++pass) {
        uint idx = lid + pass * 128; // 0..1023
        uint rr = idx >> 5;
        uint cc = idx & 31;
        if (r0 + rr < R && n0 + cc < N) {
            Y[(r0 + rr) * N + (n0 + cc)] = half(OutScratch[rr][cc]);
        }
    }
}
)MSL";

static NSString *const kBFloatMSL = @R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

kernel void gemm_bf16_64x64(
    device const bfloat *A [[buffer(0)]],
    device const bfloat *B [[buffer(1)]],
    device float *C [[buffer(2)]],
    constant uint3 &dims [[buffer(3)]], // M, N, K
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lid [[thread_index_in_threadgroup]])
{
    const uint M = dims.x, N = dims.y, K = dims.z;
    const uint row0 = tgid.y * 64;
    const uint col0 = tgid.x * 64;

    threadgroup bfloat As[64][40];
    threadgroup bfloat Bs[32][72];

    const uint sg_r = (simd_id >> 1) * 32;
    const uint sg_c = (simd_id & 1) * 32;

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0; k0 < K; k0 += 32) {
        #pragma unroll
        for (uint p = 0; p < 4; ++p) {
            uint linear = lid + p * 128;
            uint r = linear >> 3;
            uint c = (linear & 7) << 2;
            uint2 v = *(device const uint2 *)(A + (row0 + r) * K + (k0 + c));
            *(threadgroup uint2 *)(&As[r][c]) = v;
        }
        #pragma unroll
        for (uint p = 0; p < 4; ++p) {
            uint linear = lid + p * 128;
            uint r = linear >> 4;
            uint c = (linear & 15) << 2;
            uint2 v = *(device const uint2 *)(B + (k0 + r) * N + (col0 + c));
            *(threadgroup uint2 *)(&Bs[r][c]) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_bfloat8x8 a_frag[4];
            simdgroup_bfloat8x8 b_frag[4];
            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                simdgroup_load(a_frag[i], &As[sg_r + i * 8][kk], 40);
            }
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                simdgroup_load(b_frag[j], &Bs[kk][sg_c + j * 8], 72);
            }
            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], a_frag[i], b_frag[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            simdgroup_store(acc[i][j], C + (row0 + sg_r + i * 8) * N + (col0 + sg_c + j * 8), N);
        }
    }
}
)MSL";

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static id<MTLComputePipelineState> makePSO(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "Missing kernel function: %s\n", name.UTF8String);
        exit(1);
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "Pipeline error (%s): %s\n", name.UTF8String, err.localizedDescription.UTF8String);
        exit(1);
    }
    return pso;
}

struct CrossoverRow {
    uint32_t R;
    std::string kernel;
    double ms_total;
    double us_per_mat;
    double bw_gib_s;
    double tflops;
};

int main(int argc, char **argv) {
    @autoreleasepool {
        std::string json_out = "bench/results/m4max_bw_probe.json";
        if (argc >= 2) json_out = argv[1];

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "No Metal device found.\n");
            return 1;
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];

        bool apple9 = [dev supportsFamily:MTLGPUFamilyApple9];
        double max_ws_gib = (double)dev.recommendedMaxWorkingSetSize / (1024.0 * 1024.0 * 1024.0);
        double max_buf_gib = (double)dev.maxBufferLength / (1024.0 * 1024.0 * 1024.0);

        printf("=== Metal Hardware Probe ===\n");
        printf("Device: %s\n", dev.name.UTF8String);
        printf("Apple9 family: %s | recommendedMaxWorkingSetSize: %.2f GiB | maxBufferLength: %.2f GiB\n",
               apple9 ? "YES" : "NO", max_ws_gib, max_buf_gib);

        NSError *err = nil;
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeFast;
        id<MTLLibrary> lib = [dev newLibraryWithSource:kCommonMSL options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "MSL compile error: %s\n", err.localizedDescription.UTF8String);
            return 1;
        }

        // Probe simdgroup_bfloat8x8
        bool bf16_sg_supported = false;
        id<MTLLibrary> bfLib = nil;
        std::string bf16_status = "unsupported";
        {
            MTLCompileOptions *bopts = [MTLCompileOptions new];
            bopts.mathMode = MTLMathModeFast;
            NSError *berr = nil;
            bfLib = [dev newLibraryWithSource:kBFloatMSL options:bopts error:&berr];
            if (bfLib) {
                id<MTLFunction> fn = [bfLib newFunctionWithName:@"gemm_bf16_64x64"];
                id<MTLComputePipelineState> pso = fn ? [dev newComputePipelineStateWithFunction:fn error:&berr] : nil;
                if (pso) {
                    bf16_sg_supported = true;
                    bf16_status = "compiled_ok";
                } else {
                    bf16_status = berr ? berr.localizedDescription.UTF8String : "pso_failed";
                }
            } else {
                bf16_status = berr ? berr.localizedDescription.UTF8String : "compile_failed";
            }
        }
        printf("simdgroup_bfloat8x8: %s (%s)\n\n", bf16_sg_supported ? "YES" : "NO", bf16_status.c_str());

        // ============================================================
        // 1. Sustained Cold DRAM Bandwidth (512 MiB Read & 2x256 MiB Copy)
        // ============================================================
        id<MTLComputePipelineState> psoRead = makePSO(dev, lib, @"bw_read_f4");
        id<MTLComputePipelineState> psoCopy = makePSO(dev, lib, @"bw_copy_f4");

        const size_t kReadBytes = 512ULL * 1024 * 1024; // 512 MiB >> SLC
        const uint32_t kReadVec4 = (uint32_t)(kReadBytes / 16);
        id<MTLBuffer> bufA = [dev newBufferWithLength:kReadBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufB = [dev newBufferWithLength:kReadBytes / 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufC = [dev newBufferWithLength:kReadBytes / 2 options:MTLResourceStorageModeShared];
        // Touch pages so physical memory is wired/backed
        {
            uint32_t *p = (uint32_t *)bufA.contents;
            for (size_t i = 0; i < kReadBytes / 4; i += 1024) p[i] = (uint32_t)(i + 1);
            uint32_t *pB = (uint32_t *)bufB.contents;
            uint32_t *pC = (uint32_t *)bufC.contents;
            for (size_t i = 0; i < (kReadBytes / 2) / 4; i += 1024) { pB[i] = 1; pC[i] = 2; }
        }
        const uint32_t tgSize = 256;
        const uint32_t readGridThreads = (kReadVec4 + 15) / 16;
        const uint32_t readNumTG = (readGridThreads + tgSize - 1) / tgSize;
        id<MTLBuffer> bufSink = [dev newBufferWithLength:readNumTG * 16 options:MTLResourceStorageModePrivate];

        std::vector<double> read_times;
        for (int it = 0; it < 25; ++it) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:psoRead];
            [enc setBuffer:bufA offset:0 atIndex:0];
            [enc setBuffer:bufSink offset:0 atIndex:1];
            [enc setBytes:&kReadVec4 length:sizeof(kReadVec4) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(readNumTG, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (it >= 5) read_times.push_back(cb.GPUEndTime - cb.GPUStartTime);
        }
        double read_med_s = median(read_times);
        double read_gib_s = ((double)kReadBytes / (1024.0 * 1024.0 * 1024.0)) / read_med_s;
        double read_gb_s  = ((double)kReadBytes / 1e9) / read_med_s;

        const uint32_t kCopyVec4 = (uint32_t)((kReadBytes / 2) / 16);
        const uint32_t copyGridThreads = (kCopyVec4 + 7) / 8;
        const uint32_t copyNumTG = (copyGridThreads + tgSize - 1) / tgSize;
        std::vector<double> copy_times;
        for (int it = 0; it < 25; ++it) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:psoCopy];
            [enc setBuffer:bufB offset:0 atIndex:0];
            [enc setBuffer:bufC offset:0 atIndex:1];
            [enc setBytes:&kCopyVec4 length:sizeof(kCopyVec4) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(copyNumTG, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (it >= 5) copy_times.push_back(cb.GPUEndTime - cb.GPUStartTime);
        }
        double copy_med_s = median(copy_times);
        // 256 MiB read + 256 MiB write = 512 MiB traffic
        double copy_gib_s = ((double)kReadBytes / (1024.0 * 1024.0 * 1024.0)) / copy_med_s;
        double copy_gb_s  = ((double)kReadBytes / 1e9) / copy_med_s;

        printf("[1] Sustained DRAM Bandwidth (512 MiB cold working set):\n");
        printf("    Pure Read  : %6.1f GiB/s (%6.1f GB/s)  [median %.3f ms]\n", read_gib_s, read_gb_s, read_med_s * 1e3);
        printf("    Read+Write : %6.1f GiB/s (%6.1f GB/s)  [median %.3f ms]\n\n", copy_gib_s, copy_gb_s, copy_med_s * 1e3);

        // Release bandwidth buffers before allocating GEMM/crossover buffers
        bufA = nil; bufB = nil; bufC = nil; bufSink = nil;

        // ============================================================
        // 2. Sustained FP16 & BF16 GEMM TFLOP/s (4096 x 4096 x 4096)
        // ============================================================
        const uint32_t GM = 4096, GN = 4096, GK = 4096;
        const double gemm_flops = 2.0 * (double)GM * (double)GN * (double)GK;
        id<MTLBuffer> gA = [dev newBufferWithLength:(size_t)GM * GK * 2 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> gB = [dev newBufferWithLength:(size_t)GK * GN * 2 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> gC = [dev newBufferWithLength:(size_t)GM * GN * 4 options:MTLResourceStorageModePrivate];
        uint32_t gDims[3] = {GM, GN, GK};

        id<MTLComputePipelineState> psoFp16 = makePSO(dev, lib, @"gemm_fp16_64x64");
        std::vector<double> fp16_times;
        for (int it = 0; it < 15; ++it) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:psoFp16];
            [enc setBuffer:gA offset:0 atIndex:0];
            [enc setBuffer:gB offset:0 atIndex:1];
            [enc setBuffer:gC offset:0 atIndex:2];
            [enc setBytes:gDims length:sizeof(gDims) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(GN / 64, GM / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (it >= 3) fp16_times.push_back(cb.GPUEndTime - cb.GPUStartTime);
        }
        double fp16_med_s = median(fp16_times);
        double fp16_tflops = (gemm_flops / fp16_med_s) / 1e12;

        double bf16_tflops = 0.0, bf16_med_s = 0.0;
        if (bf16_sg_supported) {
            id<MTLComputePipelineState> psoBf16 = makePSO(dev, bfLib, @"gemm_bf16_64x64");
            std::vector<double> bf16_times;
            for (int it = 0; it < 15; ++it) {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:psoBf16];
                [enc setBuffer:gA offset:0 atIndex:0];
                [enc setBuffer:gB offset:0 atIndex:1];
                [enc setBuffer:gC offset:0 atIndex:2];
                [enc setBytes:gDims length:sizeof(gDims) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(GN / 64, GM / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (it >= 3) bf16_times.push_back(cb.GPUEndTime - cb.GPUStartTime);
            }
            bf16_med_s = median(bf16_times);
            bf16_tflops = (gemm_flops / bf16_med_s) / 1e12;
        }
        printf("[2] Sustained GPU GEMM (4096x4096x4096, FP32 accum):\n");
        printf("    FP16 (simdgroup_half8x8)  : %6.2f TFLOP/s  [median %.3f ms]\n", fp16_tflops, fp16_med_s * 1e3);
        if (bf16_sg_supported) {
            printf("    BF16 (simdgroup_bfloat8x8): %6.2f TFLOP/s  [median %.3f ms]\n", bf16_tflops, bf16_med_s * 1e3);
        }
        printf("    Prefill 2,000 tok/s gate (12 TFLOP/s req): %s\n\n",
               (std::max(fp16_tflops, bf16_tflops) >= 12.0) ? "PASS" : "BELOW_12_TFLOPS");
        gA = nil; gB = nil; gC = nil;

        // ============================================================
        // 3. Cold-DRAM Q4 g32 Compute-Bound Crossover (R = M*B in {1..128})
        // ============================================================
        id<MTLComputePipelineState> psoMR1 = makePSO(dev, lib, @"q4_g32_mr1");
        id<MTLComputePipelineState> psoMR2 = makePSO(dev, lib, @"q4_g32_mr2");
        id<MTLComputePipelineState> psoMR4 = makePSO(dev, lib, @"q4_g32_mr4");
        id<MTLComputePipelineState> psoMR8 = makePSO(dev, lib, @"q4_g32_mr8");
        id<MTLComputePipelineState> psoSG  = makePSO(dev, lib, @"q4_g32_sg_gemm_32x32");

        auto runCrossover = [&](const char *label, uint32_t N, uint32_t K, uint32_t L) -> std::vector<CrossoverRow> {
            // Total weight bytes per matrix: N*K/2 (nibbles) + N*(K/32)*4 (half2 scale+bias) = N*K*(0.5 + 0.125) = 0.625 * N * K bytes (5.0 bpw)
            size_t w_bytes = (size_t)L * N * (K / 8) * sizeof(uint32_t);
            size_t sb_bytes = (size_t)L * N * (K / 32) * 4;
            double total_weight_mib = (double)(w_bytes + sb_bytes) / (1024.0 * 1024.0);
            printf("[3] Q4 affine g32 Cold-DRAM Crossover: %s (N=%u, K=%u, %u distinct mats = %.1f MiB)\n",
                   label, N, K, L, total_weight_mib);
            printf("    %4s | %-10s | %8s | %8s | %10s | %9s\n",
                   "M*B", "BestKern", "Total ms", "us/mat", "Eff GiB/s", "TFLOP/s");
            printf("    -----+------------+----------+----------+------------+----------\n");

            id<MTLBuffer> W  = [dev newBufferWithLength:w_bytes  options:MTLResourceStorageModeShared];
            id<MTLBuffer> SB = [dev newBufferWithLength:sb_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> X  = [dev newBufferWithLength:(size_t)128 * K * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> Y  = [dev newBufferWithLength:(size_t)128 * N * 2 options:MTLResourceStorageModeShared];
            // Touch memory
            memset(W.contents, 0x55, w_bytes);
            memset(SB.contents, 0x3C, sb_bytes);
            memset(X.contents, 0x3C, (size_t)128 * K * 2);

            const std::vector<uint32_t> Rs = {1, 2, 4, 8, 16, 32, 64, 128};
            std::vector<CrossoverRow> out;

            for (uint32_t R : Rs) {
                struct Cand { std::string name; id<MTLComputePipelineState> pso; uint32_t r_tile; bool is_sg; };
                std::vector<Cand> cands;
                if (R == 1)      cands.push_back({"mr1", psoMR1, 1, false});
                else if (R == 2) cands.push_back({"mr2", psoMR2, 2, false});
                else if (R == 4) cands.push_back({"mr4", psoMR4, 4, false});
                else if (R == 8) {
                    cands.push_back({"mr8", psoMR8, 8, false});
                    cands.push_back({"sg32x32", psoSG, 32, true});
                } else {
                    cands.push_back({"mr8", psoMR8, 8, false});
                    cands.push_back({"sg32x32", psoSG, 32, true});
                }

                CrossoverRow best{};
                best.ms_total = 1e9;
                for (const auto &c : cands) {
                    std::vector<double> times;
                    for (int it = 0; it < 10; ++it) {
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:c.pso];
                        [enc setBuffer:W offset:0 atIndex:0];
                        [enc setBuffer:SB offset:0 atIndex:1];
                        [enc setBuffer:X offset:0 atIndex:2];
                        [enc setBuffer:Y offset:0 atIndex:3];
                        for (uint32_t l = 0; l < L; ++l) {
                            uint32_t params[4] = {N, K, R, l};
                            [enc setBytes:params length:sizeof(params) atIndex:4];
                            if (c.is_sg) {
                                [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, (R + 31) / 32, 1)
                                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            } else {
                                uint32_t tg_x = (N + 3) / 4; // 4 simdgroups per TG
                                uint32_t tg_y = (R + c.r_tile - 1) / c.r_tile;
                                [enc dispatchThreadgroups:MTLSizeMake(tg_x, tg_y, 1)
                                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            }
                        }
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        if (it >= 2) times.push_back(cb.GPUEndTime - cb.GPUStartTime);
                    }
                    double med_s = median(times);
                    double bytes = (double)(w_bytes + sb_bytes) + (double)L * ((size_t)R * (K + N) * 2);
                    double gib_s = (bytes / (1024.0 * 1024.0 * 1024.0)) / med_s;
                    double flops = 2.0 * (double)L * (double)R * (double)N * (double)K;
                    double tflops = (flops / med_s) / 1e12;
                    if (med_s * 1e3 < best.ms_total) {
                        best = {R, c.name, med_s * 1e3, (med_s * 1e6) / L, gib_s, tflops};
                    }
                }
                printf("    %4u | %-10s | %8.3f | %8.2f | %10.1f | %9.2f\n",
                       best.R, best.kernel.c_str(), best.ms_total, best.us_per_mat, best.bw_gib_s, best.tflops);
                out.push_back(best);
            }
            printf("\n");
            return out;
        };

        auto dense_rows = runCrossover("Dense Proj", 2048, 2048, 128); // 320 MiB cold
        auto moe_rows   = runCrossover("MoE Expert",  512, 2048, 512); // 320 MiB cold

        // Write JSON results
        std::ofstream jf(json_out);
        jf << std::fixed << std::setprecision(4);
        jf << "{\n";
        jf << "  \"device\": \"" << dev.name.UTF8String << "\",\n";
        jf << "  \"apple9\": " << (apple9 ? "true" : "false") << ",\n";
        jf << "  \"recommended_max_working_set_gib\": " << max_ws_gib << ",\n";
        jf << "  \"max_buffer_length_gib\": " << max_buf_gib << ",\n";
        jf << "  \"simdgroup_bfloat8x8\": " << (bf16_sg_supported ? "true" : "false") << ",\n";
        jf << "  \"dram_bw\": {\n";
        jf << "    \"read_gib_s\": " << read_gib_s << ",\n";
        jf << "    \"read_gb_s\": " << read_gb_s << ",\n";
        jf << "    \"copy_rw_gib_s\": " << copy_gib_s << ",\n";
        jf << "    \"copy_rw_gb_s\": " << copy_gb_s << "\n";
        jf << "  },\n";
        jf << "  \"gemm_4096_tflops\": {\n";
        jf << "    \"fp16\": " << fp16_tflops << ",\n";
        jf << "    \"bf16\": " << bf16_tflops << "\n";
        jf << "  },\n";
        auto dumpRows = [&](const char *key, const std::vector<CrossoverRow> &rows, bool comma) {
            jf << "  \"" << key << "\": [\n";
            for (size_t i = 0; i < rows.size(); ++i) {
                const auto &r = rows[i];
                jf << "    {\"R\": " << r.R << ", \"kernel\": \"" << r.kernel
                   << "\", \"ms_total\": " << r.ms_total << ", \"us_per_mat\": " << r.us_per_mat
                   << ", \"eff_gib_s\": " << r.bw_gib_s << ", \"tflops\": " << r.tflops << "}"
                   << (i + 1 < rows.size() ? "," : "") << "\n";
            }
            jf << "  ]" << (comma ? "," : "") << "\n";
        };
        dumpRows("q4_g32_dense_2048x2048", dense_rows, true);
        dumpRows("q4_g32_moe_512x2048", moe_rows, false);
        jf << "}\n";
        jf.close();
        printf("Saved JSON to %s\n", json_out.c_str());
    }
    return 0;
}
