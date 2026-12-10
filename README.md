# mometal-maxxing

![Fork of tinjakr/mometal](https://img.shields.io/badge/fork%20of-tinjakr%2Fmometal-orange)
![Platform](https://img.shields.io/badge/macOS-15%2B%20%2F%20Metal%204%20Apple%20Silicon-black)
![Language](https://img.shields.io/badge/C%2B%2B20%20%2F%20Metal%204%20%2F%20ANE-blue)
![License](https://img.shields.io/badge/license-MIT-green)

> **An experimental max-performance fork of [`tinjakr/mometal`](https://github.com/tinjakr/mometal) built to squeeze every last drop of throughput out of Apple Silicon (M4 Max + Metal 4) on Qwen4-35B-A3B.**

Upstream [`mometal`](https://github.com/tinjakr/mometal) is a zero-dependency C++20, Objective-C++, Metal, and Apple Neural Engine (ANE) inference engine for Apple Silicon — pairing ANE prompt prefill, load-time-generated Metal decode kernels, lossless DFlash 2 speculative decoding, and paged Radix KV prefix caching in a single native binary.

**`mometal-maxxing`** pushes that foundation to the hardware bandwidth and dispatch ceiling on `Qwen4-35B-A3B` (`MLX-4bit g32` + `DFlash 2`), hitting **`140.5 tok/s`** raw `M=1` decode, **`341 tok/s`** greedy coding, **`193 tok/s`** at 16k warm context (`847 ms` TTFT), and up to **`708 tok/s`** on real multi-hunk code edits — with **100% lossless verification**.

---

## What's Added in `mometal-maxxing`

- **Native Metal 4 Command Queue Runner (`mi::Mtl4Runner`):** Uses macOS 27's `MTL4CommandQueue` + `MTL4ArgumentTable` natively across both Qwen4 decode/verify (`M=1..16`) and DFlash 2 drafting.
- **Disk-Cached `Q8_HC` Mixers (`320B`-superblock OLS affine `g16`):** Compresses Hyper-Connection weights from `653 → 408 MiB` across `M=1..16` while slightly *improving* perplexity over BF16 (`1.2008` vs `1.2019` @ 512, `1.6967` vs `1.6999` @ 16k).
- **Fused `M=9..16` Verification + Lossless Hybrid `DFlash 2 + ContextCopy` Tail:** Full fused `M=9..16` kernels across all 5 subsystems (`T_verify(16)` cut from `34.58 → 20.67 ms`) paired with `M=16` ContextCopy V2 (200k Monte Carlo χ² verified lossless) for **479–708 tok/s** on code editing.
- **Bit-Exact `ALIGN2` & Kernel Fusion Pass:** 2-byte-aligned `packed_ushort4` loads across MoE, GDN, Attention, and `lm_head`; `Tile320` MoE; zero-overhead fused Top-K (`M=2..16`); `M=1` shared-expert slot fusion; overlapped GDN state writeback; 1-SG Attention `combine_p2`; and safe resident PLE (`--ple-resident`).
- **Full `Q4_g32` MLX Support & Pinned `S=2048` RAM Snapshots:** Native support for `donedynamics/Qwen4-35B-A3B-MLX-4bit` (`Q4_g32`, `Q8_g32` head/BitScreen, `LogitCompactor` fix) and pinned periodic mid-prompt RAM snapshots (`pin_priority = 1`) for `1.9 ms` state restore on long-context follow-ups.

---

## `mometal-maxxing` Benchmarks (Apple M4 Max 64 GB, Metal 4, KV8)

Measured on **`donedynamics/Qwen4-35B-A3B-MLX-4bit`** (`Q4_g32` + `Q8_HC` + `Q8_g32` head + `RadixArk/Qwen4-35B-A3B-Dflash2`), quiet GPU, `~2.6 GiB` server physical footprint (`mmap` weights):

| Workload | Mode | Throughput | Notes |
|---|---|---:|---|
| Plain `M=1` Decode (no drafter) | Metal 4, `Q8_HC`, greedy | **`140.5 tok/s`** | `6.79 ms` min/tok |
| Smoke Coding (`T=0`, low effort) | Metal 4 + DFlash 2 | **`341.2 tok/s`** | `128 ms` TTFT (`1020 tok`) |
| High Reasoning (`T=0.7, pp=1.5`) | Metal 4 + DFlash 2, `high` | **`181.5 tok/s`** | `126 ms` TTFT (`2048 tok`) |
| Code Edit Stress (`4.3k` ctx, `T=0`) | Fused `M=16` Hybrid Spec | **`479.1 tok/s`** | Lossless `DFlash 2 + ContextCopy` |
| Real 4-Hunk File Edit (`T=0`) | Fused `M=16` Hybrid Spec | **`708.1 tok/s`** | 0-byte diff vs `M=1` |
| `16k` Context Warm Follow-Up (`T=0.7, pp=1.5`) | Pinned `S=2048` RAM cache | **`193.2 tok/s`** | **`847 ms`** TTFT (`1.9 ms` restore) |

---

## Upstream `mometal` Highlights

- **Fast out of the box on Qwen4-35B-A3B (4-bit, KV8, M4 Max):** up to **`235 tok/s`** greedy (`315 tok/s` high-accept coding), **`227 tok/s`** sampled (`T=0.7`), **`2,606 tok/s`** ANE prefill, and **`144 tok/s`** sampled with `--loop T=3` (72 effective layers) — with **100% lossless** distribution (`eval-ppl = 2.7444`, GPU-vs-ANE `KL = 7.3e-9`).
- **Heterogeneous ANE + GPU execution:** Runs bulk prefill projections on Apple's Neural Engine overlapped with Metal GPU attention and MoE compute (`IOSurface ↔ MTLBuffer`, `MTLSharedEvent`). Works with macOS SIP enabled; optional experimental single-copy ANE-Share eliminates duplicate weights on Qwen3.8.
- **Lossless speculative decoding:** Block-8 DFlash 2 with Bayes-optimal dynamic verify horizon (`DynHorizon`), GPU sampled candidate compaction, adaptive 1-bit BitScreen full-vocabulary head, SuffixCache / Wide-DAG prompt lookup, and 1-layer MTP fallback.
- **Zero runtime dependencies:** Pure C++20 / Objective-C++ against Apple system frameworks (`Metal`, `Foundation`, `CoreML`, `IOSurface`, `ImageIO`). No Python, no MLX, no external JSON/HTTP libraries, `< 0.8 s` cold start.
- **Drop-in OpenAI, Anthropic & Open WebUI server:** `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/messages/prewarm`, streaming `reasoning_content`, tool calls, vision, RAM COW snapshots (`0.8–2.9 ms` restore), and checksummed `MICACHE3` disk prefix caching.

---

## Upstream Reference Benchmarks (`tinjakr/mometal`, M4 Max 48 GiB, KV8)

### Qwen4-35B-A3B (`mlx-community/Qwen4-35B-A3B-4bit` + `RadixArk/Qwen4-35B-A3B-Dflash2`)

| Workload | Mode | Throughput | Quality / Notes |
|---|---|---:|---|
| Plain `M=1` Decode (no drafter) | `--no-loop`, greedy | **`161–168 tok/s`** | `5.75 ms` min/tok |
| C++ Code — Greedy (`T=0`) | `--no-loop`, DFlash 2 | **`231–235 tok/s`** | `2.63 tok/rnd`, bit-exact |
| C++ Code — Sampled (`T=0.7, p=0.95`) | `--no-loop`, DFlash 2 | **`225–227 tok/s`** | Exact target distribution |
| C++ Code — Instruct (`T=0.7, p=0.8, pp=1.5`) | `--no-loop`, DFlash 2 | **`197 tok/s`** | Penalized GPU verify |
| Prose (`mometal bench`, 256p/256g) | `--no-loop`, DFlash 2 | **`213 tok/s`** | `2.37 tok/rnd` |
| Python LRU (high-accept coding) | `--no-loop`, DFlash 2 | **`304–315 tok/s`** | `4.96 tok/rnd` |
| Full 248k Vocab (`DF_VOCAB=0`) | `--no-loop`, BitScreen | **`233 / 225 tok/s`** | Zero full-vocab penalty |
| Looped `T=3` (72 visits), Sampled (`T=0.7`) | `--loop auto`, DFlash 2 | **`144 tok/s`** | `2.83 tok/rnd` (`158–182` greedy LRU) |
| 4k / 16k Prefill (3-Slot ANE) | `--no-loop`, FP16 ANE | **`2,606 / 2,482 tok/s`** | `mean_kl = 7.25e-9`, `100%` top-1 |
| 4k / 16k Prefill (Loop-Aware ANE) | `--loop T=3`, FP16 ANE | **`1,348–1,499 / 1,365 tok/s`** | `mean_kl = 7.29e-9`, `100%` top-1 |

See [`docs/benchmarks.md`](docs/benchmarks.md) for the complete Qwen4 breakdown, quality checks, and the reproducible Qwen3.8-27B head-to-head comparison against `mlx-lm` and `Splash`.

---

## Quickstart

Requires **macOS 15.0+** on **Apple Silicon (M1–M5)**, Xcode Command Line Tools, and CMake `>= 3.24`.

### 1. Build

```bash
git clone https://github.com/rolottr/mometal-maxxing.git
cd mometal-maxxing
make          # Release build with ThinLTO into build/mometal
make test     # Run the CPU + Metal GPU test suite
```

Optional system install (`mometal` + precompiled shaders into `/usr/local`):

```bash
make install
```

### 2. Download a 4-bit MLX checkpoint

```bash
# Flagship Qwen4-35B-A3B (g64 or g32 MLX-4bit) + DFlash 2 drafter (auto-discovered from HF cache)
hf download donedynamics/Qwen4-35B-A3B-MLX-4bit   # or mlx-community/Qwen4-35B-A3B-4bit
hf download RadixArk/Qwen4-35B-A3B-Dflash2

# Optional: recurrent-depth loop adapter (T=2 / T=3)
hf download sliderforthewin/Looped-Qwen4-35B-A3B
```

### 3. Run or Serve

`mometal` resolves local paths, locally cached HuggingFace `org/repo` IDs, and built-in aliases (`qwen4`, `qwen3.8`):

```bash
# Start the OpenAI + Anthropic HTTP server on :8089 (auto-discovers DFlash 2 + ANE)
./build/mometal serve qwen4 \
  --cache-dir ~/.cache/mometal-prefix \
  --port 8089

# With T=3 recurrent-depth looping (72 effective layers + Loop-Aware ANE)
./build/mometal serve qwen4 --loop --port 8089

# With exact FP32 runtime output editing (no weight rewrite)
./build/mometal serve qwen4 --edit ~/models/edit.safetensors

# Interactive terminal chat, one-shot prompt, or benchmark
./build/mometal chat  qwen4 --temp 0.7 --top-p 0.95
./build/mometal run   qwen4 -p "Write a C++20 SPSC ring buffer." --temp 0.7
./build/mometal bench qwen4 --prompt-tokens 4096 --gen-tokens 256
```

---

## Using with Open WebUI & API Clients

### Open WebUI

Start `mometal serve` (binding `0.0.0.0` if Open WebUI runs in Docker):

```bash
./build/mometal serve qwen4 --host 0.0.0.0 --port 8089 --temp 0.7 --top-p 0.95
```

Connect Open WebUI to `http://127.0.0.1:8089/v1` (native `uvx open-webui serve`) or `http://host.docker.internal:8089/v1` (Docker) with any dummy API key (`local`). Thinking blocks stream via `delta.reasoning_content` and can be switched per chat or per model preset with `reasoning_effort` (`none`, `low`, `high`, `xhigh`).

### curl (OpenAI & Anthropic APIs)

```bash
# OpenAI chat completions (with reasoning effort)
curl http://127.0.0.1:8089/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen4-35B-A3B-4bit","reasoning_effort":"low","messages":[{"role":"user","content":"Explain Radix KV caching."}]}'

# Anthropic Messages API
curl http://127.0.0.1:8089/v1/messages \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen4-35B-A3B-4bit","max_tokens":256,"messages":[{"role":"user","content":"Hello!"}]}'
```

---

## Supported Models

| Family | Architecture | Default Acceleration | Max Context |
|---|---|---|---|
| **Qwen4-35B-A3B** (`qwen4`) | 40L hybrid (30 GDN + 10 QSA), 256-expert MoE, HC=4, 3-gram PLE | 3-slot CoreML ANE + DFlash 2 + `DynHorizon` + Loop `T=3` + `--edit` | 1M (paged Radix KV8/4/16) |
| **Qwen3.5 / Qwen3.8** (`qwen3.8`) | Dense hybrid linear/full-attention + Vision encoder | CoreML ANE or single-copy ANE-Share + DFlash 2 + optional Quest | 128k+ (paged Radix KV8/4/16) |
| **Inkling 2 Mini** | Dense hybrid + NVFP4 activation rounding | Metal 3.0/4.0 + MTP-3 | 128k |

---

## Project Layout & Documentation

```text
mometal/
├── src/
│   ├── cli/        # CLI entry point, HF cache/alias resolution
│   ├── server/     # OpenAI & Anthropic HTTP server, SSE, prewarm
│   ├── core/       # Metal runtime, tokenizer, sampler, Radix KV, MICACHE3, vision
│   ├── ane/        # CoreML ANE prefill, single-copy ANE-Share, NEON pack builder
│   ├── kgen/       # Load-time shape-specialized Metal kernel generators
│   └── models/     # qwen4/, qwen38/, inkling2/, dflash.mm
├── shaders/        # Offline-compiled Metal 3.0 / 3.1 / 4.0 shaders
├── tests/          # 20-test ctest regression & numerical-parity suite
├── benchmarks/     # Reproducible head-to-head and Quest quality harnesses
└── docs/           # Architecture, Qwen4, ANE-Share, benchmarks, configuration
```

- [Architecture Overview](docs/architecture.md)
- [Qwen4-35B-A3B Guide](docs/qwen4.md) (QSA, GDN, DFlash 2, `DynHorizon`, Loop `T=3`, `--edit`, RAM sizing)
- [ANE Prefill & Single-Copy ANE-Share](docs/ane-share.md) (SIP-safe CoreML, `model.hwx` sharing, M1–M5 `nf4`/`hf4`/`lut4`)
- [Full Benchmarks & Head-to-Head](docs/benchmarks.md) (Qwen4 full matrix & Qwen3.8 vs `mlx-lm` / `Splash`)
- [CLI, HTTP API & Environment Reference](docs/configuration.md)
- [Contributing](CONTRIBUTING.md)

## License

Released under the [MIT License](LICENSE).
