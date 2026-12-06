// Canonical 32-slab RadixKvPool GPU pointer tables (lockstep with RadixKvPool::MAX_SLABS = 32).
#pragma once

#include <metal_stdlib>
using namespace metal;

constant constexpr uint MOMETAL_KV_MAX_SLABS = 32u;

struct TfcKvSlabTableRO {
    const device uchar* k_slab[MOMETAL_KV_MAX_SLABS];
    const device uchar* v_slab[MOMETAL_KV_MAX_SLABS];
    const device half2* ks_slab[MOMETAL_KV_MAX_SLABS];
    const device half2* vs_slab[MOMETAL_KV_MAX_SLABS];
};

struct TfcKvSlabTableRW {
    device uchar* k_slab[MOMETAL_KV_MAX_SLABS];
    device uchar* v_slab[MOMETAL_KV_MAX_SLABS];
    device half2* ks_slab[MOMETAL_KV_MAX_SLABS];
    device half2* vs_slab[MOMETAL_KV_MAX_SLABS];
};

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
