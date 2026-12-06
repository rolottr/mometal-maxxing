// Kernel generator, the GPU side of the ANE linear packs (ane_builder.hpp AneLinearPack): moving activations between the
// GPU's token-major rows and the ANE's conv layout, where a pack's input and output are [channel][token] FP16 planes with
// a row stride (IOSurface bytes per row / 2).
// Pure C++ (no Metal types).
#pragma once

#include <cstdint>
#include <string>

namespace kgen {

// dst[c * p.ds + r] = DST(src[r * p.ss + c]) for r < p.R, c < p.C: a transpose through a 32 x 33 threadgroup tile.
// src_t and dst_t are "half" or "float". Buffers: 0 src, 1 dst, 2 AneTransposeRt. Grid (ceil(C / 32), ceil(R / 32))
// threadgroups of (32, 8) threads.
std::string ane_transpose(const std::string& name, const char* src_t, const char* dst_t);

struct AneTransposeRt {
    uint32_t R, C;       // rows and columns of src
    uint32_t ss, ds;     // row strides of src and dst, in elements
};

}  // namespace kgen
