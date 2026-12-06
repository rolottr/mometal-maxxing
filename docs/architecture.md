# Architecture

`mometal` is a zero-dependency C++20 / Objective-C++ / Metal inference engine built specifically for Apple Silicon unified memory (M1–M5).

## High-Level Dataflow

```mermaid
flowchart LR
    Client["CLI / OpenAI / Anthropic / Open WebUI"] --> Server["src/server (HTTP + SSE)"]
    Server --> Tok["src/core/tokenizer (Native UTF-8 / NFC)"]
    Tok --> Model["src/models (Qwen4 / Qwen3.8 / Inkling 2)"]
    Model --> ANE["src/ane (CoreML / ANE-Share Prefill)"]
    Model --> GPU["src/kgen + shaders/ (Metal 3.0/3.1/4.0)"]
    Model --> Spec["DFlash 2 + DynHorizon + SuffixCache"]
    Model --> Cache["Radix KV Pool + RAM Ring + MICACHE3"]
```

## Source Tree

```text
src/
├── cli/                 # CLI entry point, HuggingFace cache/alias resolution, subcommands
├── server/              # Single-lane OpenAI + Anthropic HTTP server, SSE streaming, prewarm
├── core/                # Metal runtime, Safetensors mmap loader, tokenizer, sampler, Radix KV,
│                        # MICACHE3 prefix cache, SuffixCache / Wide-DAG, vision encoder
├── ane/                 # CoreML ANE prefill, single-copy ANE-Share, native NEON .mlmodelc builder
├── kgen/                # Load-time Metal kernel generators (Q4 MMA, GDN, QSA, MoE, HC, PLE, Loop, DFlash)
└── models/
    ├── dflash.mm        # Block-diffusion speculative drafter runtime
    ├── qwen4/           # Qwen4-35B-A3B (GDN + QSA + 256-expert MoE + HC + PLE + Loop T=3 + --edit)
    ├── qwen38/          # Qwen3.5 / Qwen3.8 dense hybrid + vision
    └── inkling2/        # Inkling 2 Mini
```

## Core Design Principles

- **Heterogeneous ANE + GPU execution:** Long prompts run compute-heavy linear/MLP projections on Apple's 16-core Neural Engine via zero-copy `IOSurface ↔ MTLBuffer` bridging overlapped with GPU attention and MoE compute (`MTLSharedEvent` synchronization). Decode runs exclusively on the Metal GPU from 4-bit weights.
- **Load-time kernel generation (`src/kgen/`):** Rather than shipping generic dispatch loops, `mometal` generates shape-specialized Metal kernels at model load time with model dimensions (`D`, `Hq`, `Hkv`, `E`, `K`, `HC`) baked into `constexpr` bounds and compiles them into a persistent `MTLBinaryArchive` (`~1–7 ms` warm reload).
- **Cross-generation Apple Silicon portability:** All baseline kernels target Metal 3.0 (M1/Apple7 and newer). Metal 3.1 (`simdgroup_bfloat8x8` on M3/M4/M5 Apple9+) and Metal 4 (`mpp::tensor_ops::matmul2d` on M5 Apple10+) are runtime-gated behind `supportsFamily:` with verified Metal 3.0 fallbacks.
- **Zero-copy weight residency & paged KV:** Checkpoint weights are memory-mapped directly from `.safetensors`. Full-attention KV caches use a 32-token slab-indexed Copy-on-Write Radix KV pool (`KV8` default, `KV16`/`KV4` optional) that grows lazily without upfront max-context allocation.
- **Prefix caching:** A 6-slot in-RAM COW snapshot ring restores multi-turn agent state in `0.8–2.9 ms`; `--cache-dir` adds checksummed 16-byte-aligned `mmap` disk checkpoints (`MICACHE3`).
- **Native tokenizer & server:** Pure C++20 UTF-8 / UAX#15 NFC tokenizer (`~2.5 ms` on 132k tokens) and single-lane HTTP server supporting OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/models`) and Anthropic (`/v1/messages`, `/v1/messages/count_tokens`, `/v1/messages/prewarm`) endpoints with mid-prefill disconnect cancellation and prefix salvage.
