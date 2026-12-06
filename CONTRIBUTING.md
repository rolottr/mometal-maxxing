# Contributing to mometal

`mometal` is a zero-dependency C++20 / Objective-C++ / Metal inference engine for Apple Silicon (M1–M5).

## Prerequisites

- Apple Silicon Mac running macOS 15.0+
- Xcode Command Line Tools (`xcode-select --install`)
- CMake 3.24+

## Building & Testing

```bash
make          # Release build with ThinLTO into build/
make test     # Full 20-test CPU + Metal GPU ctest suite
```

All test targets build with `-Wall -Wextra -Werror`. Keep builds warning-free.

### Reference parity checks (optional)

Set `MOMETAL_QWEN4_REF` and `MOMETAL_QWEN4_QSA_REF` to run single-layer numerical checks against `mlx-lm` FP32 activation dumps (otherwise those tests report skipped and pass).

### Metal API Validation

When modifying Metal kernels, buffer bindings, or `MTLMutability` masks, test under Apple's validation layer:

```bash
MTL_DEBUG_LAYER=1 ./build/test_e2e_synthetic
MTL_DEBUG_LAYER=1 ./build/test_qwen4_loop
```

## Coding Conventions

- Format matches `.clang-format` (4-space indent, 120-column limit, C++20 / Objective-C++ ARC).
- No third-party runtime dependencies — only standard C++20 and Apple system frameworks (`Metal`, `Foundation`, `CoreML`, `CoreGraphics`, `ImageIO`, `IOSurface`).
- Performance changes must preserve exact distribution (verified via `mometal eval-ppl` KL divergence and `top1_agree_pct`) and should include before/after measurements on real hardware.
- Keep Metal kernels portable across Apple Silicon families (Metal 3.0 baseline for Apple7/Apple8 M1–M2; guard Metal 3.1 `bfloat` / Metal 4 features with runtime `supportsFamily` checks and fallbacks).
