// Native Metal 4 (macOS 26+) command-buffer runner backed by MTL4CommandQueue,
// MTL4CommandAllocator, MTL4CommandBuffer, MTL4ArgumentTable, and MTLSharedEvent.
// Exposes an id<MTLComputeCommandEncoder>-compatible proxy so existing Metal 3
// compute encode_* paths run natively on Metal 4 with automatic Metal 3 fallback.
#pragma once

#import <Metal/Metal.h>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace mi {

class MetalContext;

class Mtl4Runner {
public:
    Mtl4Runner();
    ~Mtl4Runner();
    Mtl4Runner(const Mtl4Runner&) = delete;
    Mtl4Runner& operator=(const Mtl4Runner&) = delete;

    // Initializes MTL4 queue, allocators, argument table, residency tracker, and params ring.
    // Returns false if macOS < 26, GPU lacks Metal 4, or MOMETAL_DISABLE_MTL4_QUEUE=1.
    bool init(MetalContext& ctx, size_t max_split_cbs = 8, size_t params_ring_bytes = 2u << 20);
    bool ready() const noexcept { return ready_; }

    // Registers an MTLAllocation upfront into the runner's residency set.
    void track_allocation(id alloc);

    // Begins a new GPU frame (resets allocators and parameter bump ring).
    // Caller must ensure the previous frame has finished via wait_complete().
    void begin_frame();

    // Opens a compute encoder for the current split command buffer.
    // Automatically inserts a queue-level dispatch barrier if this is not the first CB in the frame.
    id<MTLComputeCommandEncoder> begin_compute_encoder();

    // Ends the current compute encoder, ends the current MTL4CommandBuffer, and commits it to
    // the MTL4CommandQueue immediately.
    void end_encoder_and_commit(bool record_gpu_time = false);

    // Signals the shared event on the MTL4CommandQueue and waits until all committed command
    // buffers in this frame complete. Returns driver GPU span in ms when want_gpu_ms is true,
    // or commit-to-signal wall ms otherwise.
    double wait_complete(bool low_latency_spin = true, bool want_gpu_ms = false);

    // Aborts an in-flight frame safely during exception unwind.
    void abort_frame();

    // Releases residency sets and queue handles cleanly before context teardown.
    void shutdown();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool ready_ = false;
};

} // namespace mi
