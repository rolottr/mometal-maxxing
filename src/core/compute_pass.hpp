// IMP-cached Metal compute encoder wrapper + low-jitter CompletionSync for Apple Silicon M=1 decode.
// Eliminates per-dispatch ObjC msgSend overhead, redundant PSO binds, and [enc dispatchType] queries.
#pragma once

#import <Metal/Metal.h>
#import <objc/message.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>

#include "metal_bind.hpp"

namespace mi {

class ComputePass {
public:
    explicit ComputePass(id<MTLComputeCommandEncoder> enc, bool concurrent = true)
        : enc_(enc), concurrent_(concurrent) {
        if (enc_ == nil) {
            throw std::invalid_argument("ComputePass: null MTLComputeCommandEncoder");
        }
        NSObject* obj = (NSObject*)enc_;
        fn_set_pso_ = reinterpret_cast<SetPsoFn>([obj methodForSelector:@selector(setComputePipelineState:)]);
        fn_set_bufs_ = reinterpret_cast<SetBufsFn>([obj methodForSelector:@selector(setBuffers:offsets:withRange:)]);
        fn_set_bytes_ = reinterpret_cast<SetBytesFn>([obj methodForSelector:@selector(setBytes:length:atIndex:)]);
        fn_dispatch_tg_ = reinterpret_cast<DispatchTgFn>(
            [obj methodForSelector:@selector(dispatchThreadgroups:threadsPerThreadgroup:)]);
        fn_barrier_ = reinterpret_cast<BarrierFn>([obj methodForSelector:@selector(memoryBarrierWithScope:)]);
    }

    id<MTLComputeCommandEncoder> raw() const noexcept { return enc_; }
    bool is_concurrent() const noexcept { return concurrent_; }

    inline void set_pipeline(id<MTLComputePipelineState> pso) noexcept {
        if (pso == last_pso_) return;
        last_pso_ = pso;
        fn_set_pso_(enc_, @selector(setComputePipelineState:), pso);
    }

    inline void bind_buffers(std::initializer_list<BufferBinding> items, NSUInteger start_index = 0) noexcept {
        constexpr size_t kMax = 24;
        const size_t n = items.size();
        if (n == 0) return;
        if (n <= kMax) {
            __unsafe_unretained id<MTLBuffer> bufs[kMax];
            NSUInteger offs[kMax];
            size_t i = 0;
            for (const BufferBinding& b : items) {
                bufs[i] = (id<MTLBuffer>)b.buffer;
                offs[i] = static_cast<NSUInteger>(b.offset);
                ++i;
            }
            fn_set_bufs_(enc_, @selector(setBuffers:offsets:withRange:), bufs, offs, NSMakeRange(start_index, n));
        } else {
            ::bind_buffers(enc_, items, start_index);
        }
    }

    template <typename T>
    inline void set_bytes(const T& val, NSUInteger index) noexcept {
        fn_set_bytes_(enc_, @selector(setBytes:length:atIndex:), &val, sizeof(T), index);
    }

    inline void set_bytes_raw(const void* ptr, NSUInteger len, NSUInteger index) noexcept {
        fn_set_bytes_(enc_, @selector(setBytes:length:atIndex:), ptr, len, index);
    }

    inline void dispatch(MTLSize grid, MTLSize tg) noexcept {
        fn_dispatch_tg_(enc_, @selector(dispatchThreadgroups:threadsPerThreadgroup:), grid, tg);
    }

    inline void barrier() noexcept {
        if (concurrent_) {
            fn_barrier_(enc_, @selector(memoryBarrierWithScope:), MTLBarrierScopeBuffers);
        }
    }

private:
    using SetPsoFn = void (*)(id, SEL, id<MTLComputePipelineState>);
    using SetBufsFn = void (*)(id, SEL, const id<MTLBuffer> __unsafe_unretained*, const NSUInteger*, NSRange);
    using SetBytesFn = void (*)(id, SEL, const void*, NSUInteger, NSUInteger);
    using DispatchTgFn = void (*)(id, SEL, MTLSize, MTLSize);
    using BarrierFn = void (*)(id, SEL, MTLBarrierScope);

    id<MTLComputeCommandEncoder> enc_ = nil;
    id<MTLComputePipelineState> last_pso_ = nil;
    bool concurrent_ = true;
    SetPsoFn fn_set_pso_ = nullptr;
    SetBufsFn fn_set_bufs_ = nullptr;
    SetBytesFn fn_set_bytes_ = nullptr;
    DispatchTgFn fn_dispatch_tg_ = nullptr;
    BarrierFn fn_barrier_ = nullptr;
};

// Low-jitter command-buffer completion wait: polls status with __builtin_arm_yield() for fast
// M=1 decode (<15ms) or delegates to waitUntilCompleted when MOMETAL_POWER_SAVE_WAIT=1 is set.
// Safe to call on already-committed MTLCommandBuffers (never calls addCompletedHandler: post-commit).
class CompletionSync {
public:
    static bool power_save_enabled() noexcept {
        const char* v = std::getenv("MOMETAL_POWER_SAVE_WAIT");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }

    static void wait(id<MTLCommandBuffer> cb, bool low_latency_spin = false) {
        if (cb == nil) return;
        if (!low_latency_spin || power_save_enabled()) {
            [cb waitUntilCompleted];
            return;
        }
        // Cache IMP for -[MTLCommandBuffer status] to avoid repeated objc_msgSend during short spin.
        using StatusFn = MTLCommandBufferStatus (*)(id, SEL);
        NSObject* obj = (NSObject*)cb;
        const StatusFn fn_status = reinterpret_cast<StatusFn>([obj methodForSelector:@selector(status)]);
        const auto t_start = std::chrono::steady_clock::now();
        uint32_t spins = 0;
        while (fn_status(cb, @selector(status)) < MTLCommandBufferStatusCompleted) {
#if defined(__aarch64__)
            __builtin_arm_yield();
#endif
            if ((++spins & 4095u) == 0u) {
                // Spin up to 25 ms for fast decode/verify steps; hand back the P-core on long prefills.
                const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t_start).count();
                if (elapsed_ms >= 25) {
                    [cb waitUntilCompleted];
                    return;
                }
            }
        }
    }
};

} // namespace mi
