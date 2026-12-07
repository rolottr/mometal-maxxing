// Canonical 32-slab RadixKvPool GPU pointer tables & unpack helpers (lockstep with RadixKvPool::MAX_SLABS = 32).
#pragma once

#include <metal_stdlib>
using namespace metal;

constant constexpr uint MOMETAL_KV_MAX_SLABS = 32u;
constant constexpr uint MOMETAL_KV_SLAB_MASK = MOMETAL_KV_MAX_SLABS - 1u;
constant constexpr uint MOMETAL_KV_PAGE_SHIFT = 5u;
constant constexpr uint MOMETAL_KV_PAGE_MASK  = 31u;

inline uint kv_slab_idx(uint entry) {
    return (entry >> 16u) & MOMETAL_KV_SLAB_MASK;
}

inline uint kv_slot_idx(uint entry) {
    return entry & 0xFFFFu;
}

struct KvSlabTableRO {
    const device uchar* k_slab[MOMETAL_KV_MAX_SLABS];
    const device uchar* v_slab[MOMETAL_KV_MAX_SLABS];
    const device half2* ks_slab[MOMETAL_KV_MAX_SLABS];
    const device half2* vs_slab[MOMETAL_KV_MAX_SLABS];
};

struct KvSlabTableRW {
    device uchar* k_slab[MOMETAL_KV_MAX_SLABS];
    device uchar* v_slab[MOMETAL_KV_MAX_SLABS];
    device half2* ks_slab[MOMETAL_KV_MAX_SLABS];
    device half2* vs_slab[MOMETAL_KV_MAX_SLABS];
};

using TfcKvSlabTableRO = KvSlabTableRO;
using TfcKvSlabTableRW = KvSlabTableRW;

struct TfcQ4KvSlabTableRO {
    const device uchar* k_slab[MOMETAL_KV_MAX_SLABS];
    const device uchar* v_slab[MOMETAL_KV_MAX_SLABS];
    const device half2* ks_slab[MOMETAL_KV_MAX_SLABS];
    const device half2* vs_slab[MOMETAL_KV_MAX_SLABS];
    const device uchar* bk_slab[MOMETAL_KV_MAX_SLABS];
};

struct TfcQ4KvSlabTableRW {
    device uchar* k_slab[MOMETAL_KV_MAX_SLABS];
    device uchar* v_slab[MOMETAL_KV_MAX_SLABS];
    device half2* ks_slab[MOMETAL_KV_MAX_SLABS];
    device half2* vs_slab[MOMETAL_KV_MAX_SLABS];
    device uchar* bk_slab[MOMETAL_KV_MAX_SLABS];
};
