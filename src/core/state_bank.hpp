#pragma once

#include "memory_governor.hpp"
#include "radix_kv.hpp"

#include <cstddef>
#include <cstdint>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace mi {

// Compile-time invariants locking the 32-slab 1M-token RadixKvPool schedule across host and MSL shaders.
static_assert(RadixKvPool::MAX_SLABS == 32u, "RadixKvPool::MAX_SLABS must be 32 (lockstep with MSL KvSlabTable)");

constexpr uint32_t kv_slab_schedule_total_pages() noexcept {
    uint32_t sum = 0u;
    for (uint32_t i = 0u; i < RadixKvPool::MAX_SLABS; ++i) {
        sum += RadixKvPool::SLAB_SCHEDULE[i];
    }
    return sum;
}

constexpr uint32_t kv_slab_schedule_max_pages() noexcept {
    uint32_t mx = 0u;
    for (uint32_t i = 0u; i < RadixKvPool::MAX_SLABS; ++i) {
        if (RadixKvPool::SLAB_SCHEDULE[i] > mx) mx = RadixKvPool::SLAB_SCHEDULE[i];
    }
    return mx;
}

static_assert(kv_slab_schedule_total_pages() * RadixKvPool::PAGE_TOK == 1048576u,
              "32-slab KV schedule must total exactly 1,048,576 tokens (1M)");
static_assert(kv_slab_schedule_max_pages() <= 1536u,
              "Max single KV slab must stay <= 1536 pages (49,152 tokens) to avoid 2.5 GiB allocation spikes");

#ifdef __OBJC__
namespace state_bank {

// Mark an idle RAM snapshot's GPU state buffer Volatile after its capture blit finishes so macOS
// can reclaim its backing pages under memory pressure instead of swapping active model weights.
inline void mark_buffer_volatile(id buf) noexcept {
    if (buf == nil) return;
    [(id<MTLBuffer>)buf setPurgeableState:MTLPurgeableStateVolatile];
}

// Transition a snapshot buffer back to NonVolatile before restoring from it.
// Returns false if macOS already purged the buffer (MTLPurgeableStateEmpty), signaling that the
// snapshot must be discarded and the caller should fall back to disk/prefill.
inline bool pin_buffer_nonvolatile(id buf) noexcept {
    if (buf == nil) return true;
    MTLPurgeableState prev = [(id<MTLBuffer>)buf setPurgeableState:MTLPurgeableStateNonVolatile];
    return prev != MTLPurgeableStateEmpty;
}

// Explicitly discard and release a snapshot's GPU state buffer on eviction.
inline void discard_and_release_buffer(__strong id& buf) noexcept {
    if (buf == nil) return;
    [(id<MTLBuffer>)buf setPurgeableState:MTLPurgeableStateEmpty];
    buf = nil;
}

} // namespace state_bank
#endif

} // namespace mi
