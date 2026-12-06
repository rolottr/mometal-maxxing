// Generated kernels for Qwen4 recurrent-depth loop adapters (src/models/qwen4/qwen4_loop.mm):
//   - FourStreamWorkspaceEntry (ENTRY_PREP -> PROJ_A [+ REDUCE] -> ENTRY_APPLY)
//   - GroupedCrossPassMixer    (MIXER_PREP -> PROJ_A [+ REDUCE] -> MIXER_APPLY)
//   - LoopCD-Hidden            (LOOP_CD: per-stream or global RMS-matched extrapolation)
//
// Shapes (D, HC) are baked into the generated Metal source; row count M, low-rank R, eps, and mode flags stay
// run-time arguments. Pure C++ (no Metal types).
#pragma once

#include "kgen.hpp"

#include <cstdint>
#include <string>

namespace kgen {

struct LoopShape {
    uint32_t D = 2048;   // stream width (hidden_size, multiple of 256)
    uint32_t HC = 4;     // hyper-connection stream count
};

enum LoopRole : int {
    LOOP_ENTRY_PREP = 0,
    LOOP_MIXER_PREP,
    LOOP_GEMM_M8,
    LOOP_GEMM_T64,
    LOOP_PROJ_A_REDUCE,
    LOOP_ENTRY_MIX_REDUCE,
    LOOP_ENTRY_APPLY,
    LOOP_MIXER_APPLY,
    LOOP_CD,
    LOOP_COUNT
};

std::string loop_name(int role, const LoopShape& s);
bool loop_supported(const LoopShape& s, std::string* why_not = nullptr);
Library loop_library(const LoopShape& s, std::string* why_not = nullptr);

}  // namespace kgen
