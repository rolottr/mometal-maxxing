# mometal-maxxing

![Fork of tinjakr/mometal](https://img.shields.io/badge/fork%20of-tinjakr%2Fmometal-orange)
![Platform](https://img.shields.io/badge/macOS-15%2B%20%2F%20Metal%204%20Apple%20Silicon-black)
![Language](https://img.shields.io/badge/C%2B%2B20%20%2F%20Metal%204%20%2F%20ANE-blue)
![License](https://img.shields.io/badge/license-MIT-green)

> **An experimental max-performance fork of [`tinjakr/mometal`](https://github.com/tinjakr/mometal) built to squeeze every last drop of throughput out of Apple Silicon (M4 Max + Metal 4) on Qwen4-35B-A3B.**

Upstream [`mometal`](https://github.com/tinjakr/mometal) is a zero-dependency C++20, Objective-C++, Metal, and Apple Neural Engine (ANE) inference engine for Apple Silicon — pairing ANE prompt prefill, load-time-generated Metal decode kernels, lossless DFlash 2 speculative decoding, and paged Radix KV prefix caching in a single native binary.

**`mometal-maxxing`** pushes that foundation to the hardware bandwidth and dispatch ceiling on `Qwen4-35B-A3B` (`MLX-4bit g32` + `DFlash 2`), hitting **`141.6 tok/s`** lossless `M=1` decode (**`169.3 tok/s`** calibrated `Q3_MoE + Q4_HC/head`), **`352.6 tok/s`** greedy coding, **`848.7 tok/s`** on multi-hunk Copy-32 code edits (bit-exact vs `M=1`), **`2,861 tok/s`** 3-slot ANE+GPU 16k prefill, **`411.8 ms`** warm 18k TTFT, and **`344.2 tok/s`** aggregate batched speculative decode at `B=4` (`12–13×` lower tail TTFT).

---

## What's Added in `mometal-maxxing`

- **Native Metal 4 Runner (`mi::Mtl4Runner`) & Full `kDecodeRows=32` v6 Grouped MoE:** Runs `MTL4CommandQueue` + `MTL4ArgumentTable` natively across decode/verify (`M=1..32`) and DFlash 2 drafting (`--metal-runner mtl4|mtl3`). Adds a zero-spill 2-bucket grouped MoE kernel (`--moe-batched grouped|per-slot`) for `Q4_g32`, `Q4_g64`, and `Q3_g64` at `M=17..32` plus vectorized `grid_y=ceil_div(M,16)` `Q8_head` (`5.30 → 2.53 ms` at `M=32`), cutting total `M=32` verify latency from **`55.25 → 35.99 ms`** GPU.
- **Lossless Tree-16/24 + Copy-32 Verification & Fused `GDN`/`QSA` Kernels:** Lossless CanOT2/KH-BTV tree verification (`--spec-tree auto|tree16|tree24|off`) with Bayes-optimal `DynHorizon`, fused 1024-thread `CHUNK=16` `tfc_q4d_gdn_core_m16` (`-3.44 ms` at `M=32`), 40-core `dv4` GDN path commit, and wave-aligned QSA split-KV (`splits=10`), achieving **`848.7 tok/s`** on 1200-token multi-hunk edits with **0-token diff vs `M=1`**.
- **Calibrated Quantization Presets (`Q4_g64`, `Q3/Q2.5 MoE`, `Q8/Q6/Q4 HC`, `Q6/Q4 Head`, `Q4` DFlash 2):** Disk-cached `Q8_HC` (`1.2008` / `1.6967` PPL, lossless), `Q6_HC` v11, `Q4_HC`, v2 `Q3`/`Q2.5` MoE, single-buffer `160B` `Q4_HEAD_G32` & `Q6_HEAD` (`M=1..32`), and OLS `Q4` DFlash 2 (`--dflash-bits 4`, preserving BitScreen `bs_mode=2`) scaling plain `M=1` decode up to **`169.3 tok/s`** (`5.56 ms` min = `180 tok/s` peak) with verified PPL/KL curves.
- **3-Slot CoreML ANE Prefill (`silu=tanh-v2`) & `B=2..4` Batched Speculative Decode:** Overlapped 3-slot FP16 CoreML ANE + GPU prefill (`--ane-models`, `--ane-prefill on`) reaching **`2,861.3 tok/s`** cold 16k prefill (`-32.0%` latency vs GPU-only); true multi-slot batched speculative decode (`--max-batch 4`, `forward_batch_spec`) over `kDecodeRows=32`; non-volatile pinned (`pin_priority >= 2`) shared prefix snapshots (`2.51×` faster 8-way 16k shared bursts); and live runtime inspection/tuning via `GET /v1/engine/info` & `POST /v1/engine/config`.

---

## `mometal-maxxing` Benchmarks (Apple M4 Max 64 GB, Metal 4, KV8, `e266268`)

### Lossless `Q4_g32` (`donedynamics/Qwen4-35B-A3B-MLX-4bit` + `Q8_HC` + `Q8_head` + `DFlash 2`)

Quiet GPU, `0.000 GiB` macOS swap delta, `eval-ppl = 1.2008 @ 512` / `1.6967 @ 16k`, greedy `T=0` Copy-32 token-exact vs `M=1`:

| Workload | Mode | Throughput | Notes |
|---|---|---:|---|
| Plain `M=1` Decode (no drafter) | Metal 4, `Q8_HC`, greedy | **`138.5–141.6 tok/s`** | `6.70 ms` min GPU |
| Smoke Coding (`T=0`) | Metal 4 + DFlash 2 (`tree16`) | **`310.5–352.6 tok/s`** | `126–151 ms` TTFT (`LruCache` CLI: `352.6`) |
| DFlash 2 Bench (`T=0` / `T=0.7, pp=1.5`) | `tree24` / `tree16` (`--dflash-bits 4`) | **`261.0 / 245.1 tok/s`** | Lossless verification |
| Multi-Hunk Edit (`1200t`, `T=0`) | Fused `M=32` Copy-32 + v6 MoE | **`848.7 tok/s`** | `35.99 ms` `M=32` GPU; **EXACT vs `M=1`** |
| Code Edit Stress (`5.5k` ctx, `T=0`) | HTTP `stress_probe`, Hybrid Spec | **`377.9 tok/s`** | `2,367 ms` TTFT |
| High Reasoning (`T=0.7, pp=0 / 1.5`) | Metal 4 + DFlash 2, `high` | **`196.2 / 206.6 tok/s`** | `156.2 tok/s` prose (`T=0.7, pp=1.5`) |
| `16k` Cold Prefill (Bench / 18k HTTP) | 3-Slot CoreML ANE + GPU | **`2,861.3 tok/s`** | `5,726 ms` bench (`-32%`); `6,518 ms` 18k TTFT |
| `18k` Warm Cache Follow-Up | Pinned RAM snapshot (`pin_priority>=2`) | **`178–211 tok/s`** | **`411.8 ms`** TTFT (`2.06×` faster than `847 ms`) |
| Concurrent Batched Decode (`B=2` / `B=4`, `T=0`) | `--max-batch 4`, `forward_batch_spec` | **`287.8 / 344.2 tok/s`** | Tail TTFT **`279–302 ms`** (`12–13×` lower vs serial) |
| Concurrent Batched Decode (`B=2` / `B=4`, `T=0.7 pp=1.5`) | `--max-batch 4`, `forward_batch_spec` | **`251.5 / 292.7 tok/s`** | `8×16k` shared burst: **`24.9 s`** (`2.51×` faster) |

> **`M=32` Roofline (`Q4_g32`, `35.99 ms` GPU / `37.73 ms` profiled vs `55.25 ms` initial):** `moe=19.44 ms` (`-12.93`), `gdn=7.85 ms` (`-3.44`), `hc=4.29 ms`, `attn=3.19 ms` (`-0.71`), `head=2.53 ms` (`-2.77`), `ple=0.23 ms`, `commit=0.20 ms`.

### Calibrated Speed/Quality Quantization Presets (M4 Max, Metal 4, KV8)

| Preset (`--dflash-bits 4`) | `M=1` Decode | DFlash 2 | Copy-32/16 | `PPL @ 512` | `PPL @ 16k` |
|---|---:|---:|---:|---:|---:|
| **`Q4_g32` + `Q8_HC` + `Q8_head`** *(Lossless Default)* | `141.6 tok/s` (`6.70 ms`) | `261.0 tok/s` | **`848.7 tok/s`** | `1.2008` | `1.6967` |
| **`Q4_g64-cal` + `Q6_HC` + `Q6_head`** | `150.9 tok/s` (`6.37 ms`) | `246.3 tok/s` | `739.9 tok/s` | `1.2076` | `1.7325` |
| **`Q4_g64-cal` + `Q4_HC` + `Q4_head`** | `160.7 tok/s` (`5.92 ms`) | `257.3 tok/s` | `744.3 tok/s` | `1.2216` | `1.7607` |
| **`Q4_g64-full` + `Q6_HC` + `Q6_head`** | `152.6 tok/s` (`6.17 ms`) | `264.8 tok/s` | `812.0 tok/s` | `1.1715` | `1.8276` |
| **`Q4_g64-full` + `Q4_HC` + `Q4_head`** | **`164.9 tok/s`** (`5.73 ms`) | `252.9 tok/s` | **`843.1 tok/s`** | `1.1839` | `1.8568` |
| **`Q4_g64-full` + `Q3_MoE` + `Q4_HC` + `Q4_head`** | **`169.3 tok/s`** (`5.56 ms`) | **`270.5 tok/s`** | **`835.1 tok/s`** | `1.2304` | `1.8156` |
| **`Q4_g32` + `Q2.5_MoE` + `Q4_HC` + `Q4_head`** | `158.6 tok/s` (`5.92 ms`) | `259.9 tok/s` | — | `1.3082` | `1.8751` |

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
