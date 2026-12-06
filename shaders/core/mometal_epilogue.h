// Canonical MSL epilogue helpers for offline TFC shaders.
#pragma once

#include "mometal_load.h"

namespace tfc_epi {

constant constexpr uint STORE  = 0u;
constant constexpr uint ARGMAX = 1u;

inline void store_f32_or_f16(device float* y_f32, device half* y_f16, ulong idx, float v, bool out_f16, bool add_res) {
    if (out_f16) {
        const float cur = add_res ? float(y_f16[idx]) : 0.0f;
        y_f16[idx] = tfc_clamp_h(cur + v);
    } else {
        const float cur = add_res ? y_f32[idx] : 0.0f;
        y_f32[idx] = cur + v;
    }
}

} // namespace tfc_epi
