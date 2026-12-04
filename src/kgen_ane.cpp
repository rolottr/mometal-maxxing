// Kernel generator, the GPU side of the ANE linear packs. See kgen_ane.hpp.
#include "kgen_ane.hpp"

namespace kgen {

std::string ane_transpose(const std::string& name, const char* src_t, const char* dst_t) {
    const std::string S = src_t, D = dst_t;
    return R"K(
#ifndef KGEN_ANE_TRANSPOSE_RT
#define KGEN_ANE_TRANSPOSE_RT
struct AneTransposeRt { uint R; uint C; uint ss; uint ds; };
#endif
kernel void )K" + name + R"K((const device )K" + S + R"K(* src [[buffer(0)]], device )K" + D + R"K(* dst [[buffer(1)]],
    constant AneTransposeRt& p [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]], uint2 t [[thread_position_in_threadgroup]]) {
    threadgroup float tile[32][33];
    const uint c0 = tg.x * 32u, r0 = tg.y * 32u;
    for (uint i = t.y; i < 32u; i += 8u) {
        const uint r = r0 + i, c = c0 + t.x;
        if (r < p.R && c < p.C) tile[i][t.x] = float(src[ulong(r) * p.ss + c]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t.y; i < 32u; i += 8u) {
        const uint c = c0 + i, r = r0 + t.x;
        if (r < p.R && c < p.C) dst[ulong(c) * p.ds + r] = )K" + D + R"K((tile[t.x][i]);
    }
})K";
}

}  // namespace kgen
