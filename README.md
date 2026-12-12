# mometal-maxxing

![Fork of tinjakr/mometal](https://img.shields.io/badge/fork%20of-tinjakr%2Fmometal-orange)
![Platform](https://img.shields.io/badge/macOS-15%2B%20%2F%20Metal%204%20Apple%20Silicon-black)
![Language](https://img.shields.io/badge/C%2B%2B20%20%2F%20Metal%204%20%2F%20ANE-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**mometal-maxxing** is an experimental Apple Silicon fork of [tinjakr/mometal](https://github.com/tinjakr/mometal) for running Qwen4-35B-A3B locally. It adds support for Donedynamics MLX 4-bit g32 weights, Metal 4 execution, speculative verification of up to 32 tokens, and batching for up to four requests.

[Quickstart](#quickstart) · [Upstream comparison](#comparison-with-the-original-repository) · [Benchmark guide](lab/README.md) · [Changes from upstream](https://github.com/rolottr/mometal-maxxing/compare/1d0bf89...e266268) · [Local chat UI](lab/scripts/serve_ui.py)

## Qwen4-35B-A3B on M4 Max · 64 GB

**265.57 tok/s with DFlash 2 · 848.69 tok/s copying code · 2,861 tok/s processing a 16K prompt**

The largest latency gains came from reusing context and batching requests. Reusing a cached prefix cut the wait for the first token on an 18K follow-up **from 9.48 s to 412 ms (23×)**. With four concurrent requests, the longest wait for a first token fell from **3.64 s to 302 ms**.

### Throughput

| Workload | Earlier tok/s | Later tok/s | Gain |
|---|---:|---:|---:|
| Raw decode, first g32 build → current default | [127.51](lab/bench/results/comparison/) | [142.32](lab/bench/results/comparison/) | **+11.6%** |
| DFlash 2, first g32 build → current default | [227.98](lab/bench/results/comparison/) | [265.57](lab/bench/results/comparison/) | **+16.5%** |
| Raw decode, first g32 build → lower-precision Q3 experts | [127.51](lab/bench/results/comparison/) | [168.53](lab/bench/results/w3_final/g64full_q3_hc4_h4_m1.log) | **+32.2%** |
| High reasoning effort, presence penalty 1.5 | [133.7](lab/bench/results/stress_mometal_donedynamics_inco_df2.json) | [174.6](lab/bench/results/w3_final_stress.json) | **+30.6%** |
| Code editing, 1,536 output tokens | [310.3](lab/bench/results/stress_mometal_donedynamics_inco_df2.json) | [377.9](lab/bench/results/w3_final_stress.json) | **+21.8%** |
| Copy-32, 1,200 output tokens, 99.6% draft acceptance | [546.89](lab/bench/results/w1_tree/summary.log#L74) | [848.69](lab/bench/results/w3_final/summary.log#L59) | **+55.2%** |
| 16K prefill, GPU only → Neural Engine + GPU | [1,946.6](lab/bench/results/w1_ane_batch/bench_16k_ane_off.log) | [2,861.3](lab/bench/results/w1_ane_batch/bench_16k_ane_on.log) | **+47.0%** |

### Latency

| Measurement | Earlier | Later | Improvement |
|---|---:|---:|---:|
| 18K follow-up, time to first token | [9,480.8 ms](lab/bench/results/stress_mometal_donedynamics_inco_df2.json) | [411.8 ms](lab/bench/results/w3_final_stress.json) | **23.0× faster** |
| 18K cold prompt, time to first token | [9,739.8 ms](lab/bench/results/stress_mometal_donedynamics_inco_df2.json) | [6,517.5 ms](lab/bench/results/w3_final_stress.json) | **1.49× faster** |
| Four concurrent requests, longest wait for a first token, serial → batched | [3,641.2 ms](lab/bench/results/w1_ane_batch/summary.log#L155) | [302.0 ms](lab/bench/results/w3_final/summary.log#L164) | **12.1× faster** |
| GPU time to verify 32 tokens | [56.31 ms](lab/bench/results/w1_tree/summary.log#L105) | [35.99 ms](lab/bench/results/w3_final/summary.log#L62) | **36.1% less time** |

**How to read the numbers.** The first two throughput rows compare three-run medians within this fork. The default changes the hyper-connection mixers from BF16 to Q8. Keeping BF16 gave **+5.3% raw** and **+3.5% with DFlash 2**. The remaining rows compare individual runs across development stages or settings. Q3 trades precision for speed. Code-edit prompts grew from 4,272 to 5,482 tokens, and the long prompts varied by about 250 tokens.

**Why raw decode improved less.** [Hardware profiling](lab/bench/results/roofline_baseline.md) put single-token decode at 79.5% of measured memory bandwidth. The expert gate and up projections and the output head each reached about 96%. That left less room to accelerate individual tokens. Copy-32 verifies many proposed tokens together, while the [cached follow-up](lab/bench/results/w3_final/serve_8089.log#L28-L29) reused 17,408 of 18,056 prompt tokens from RAM.

## M4 Max benchmarks

### Comparison with the original repository

| Measurement | [Original mometal](https://github.com/tinjakr/mometal/blob/1d0bf89a47a74945ae0a8afb0aaeea805981bccd/docs/benchmarks.md) | This fork |
|---|---:|---:|
| M4 Max memory | 48 GiB | 64 GB |
| Qwen4 target / DFlash 2 drafter | mlx-community / RadixArk | Donedynamics g32 / incoai |
| Raw decode | 161–168 tok/s | 142.32 tok/s |
| Greedy speculative decode | 231.4 tok/s, C++ ring buffer | 265.57 tok/s, built-in 512-token prompt |
| 16k ANE + GPU prefill | 2,387–2,482 tok/s | [2,861.3 tok/s](lab/bench/results/w1_ane_batch/bench_16k_ane_on.log) |

The original repository reports higher raw throughput. The setups differ in weights, prompts, drafters and memory. We built the upstream revision at the fork point and [confirmed its loader rejects this g32 checkpoint](lab/bench/results/comparison/upstream.log). The percentages below use a baseline that can load the same weights.

### Controlled comparison on one machine

Median of three runs per mode, each with a 512-token prompt, 512 output tokens, KV8 and GPU prefill. The DFlash 2 runs use the same drafter. Decode speed excludes loading and prompt processing.

| Engine and mixer precision | Raw tok/s | DFlash 2 tok/s | Raw change | DFlash 2 change |
|---|---:|---:|---:|---:|
| First g32 support, `6b9c807`, BF16 | 127.51 | 227.98 | Baseline | Baseline |
| `e266268`, `--hc-bits 16`, BF16 | 134.27 | 236.06 | +5.3% | +3.5% |
| `e266268`, default Q8 | **142.32** | **265.57** | **+11.6%** | **+16.5%** |

[All 18 timed runs](lab/bench/results/comparison) · [Reproduction commands](lab/README.md#run-the-comparison) · [Comparison script](lab/scripts/compare_g32.sh)

The default changes hyper-connection mixer precision. These measurements establish throughput only. We have no matched LiveCodeBench, Terminal-Bench or DeepSWE evaluation.

### Other workloads

| Workload | Result |
|---|---:|
| [C++ LRU cache via HTTP](lab/bench/results/w3_final_smoke.json), 512 output tokens | 310.5 tok/s |
| [Four simultaneous greedy streams](lab/bench/results/w3_final/summary.log), combined | 324.3 tok/s |

These single runs depend on the prompt. Copy-32 reuses text from the input, so it is most useful for edits with long unchanged sections. A separate [512-token comparison](lab/bench/results/w3_final/summary.log) matched ordinary greedy output byte for byte.

## Changes in this fork

- **Model support.** Load g32 weights with BF16 hyper-connection mixers and an 8-bit output head. Choose mixer, expert, drafter and head precision independently. See the [quantization script](lab/scripts/quant_qwen4.py) and [precision experiments](lab/bench/results/w2_quant).
- **Metal execution.** The Metal 4 runner uses argument tables, grouped expert kernels, fused Gated DeltaNet operations and sparse attention kernels. Compare `--metal-runner mtl4` with `mtl3`. See [profiling notes](lab/bench/results/roofline_baseline.md).
- **Speculation.** Try `--spec-mode tree24` for generation or `--spec-mode copy32 --max-verify-tokens 32` when editing existing text.
- **Serving.** Use `--max-batch 4` for concurrent streams, inspect `/v1/engine/info` and tune runtime options using `/v1/engine/config`. The [lab directory](lab/) includes the chat UI, server launcher, bandwidth probe and raw logs.

**Test status.** The [local CTest run](lab/bench/results/comparison/ctest.log) passed 15 tests, skipped 11 and failed one. Four embedded shader checks failed in `test_v2_gpu_gates` because the offline Metal toolchain was unavailable. The benchmark build used runtime shader compilation.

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
hf download incoai/Qwen4-35B-A3B-DFlash2

# Optional: recurrent-depth loop adapter (T=2 / T=3)
hf download sliderforthewin/Looped-Qwen4-35B-A3B
```

### 3. Run or Serve

`mometal` resolves local paths, locally cached HuggingFace `org/repo` IDs, and built-in aliases (`qwen4`, `qwen3.8`):

```bash
# Serve the g32 model and drafter used for the comparison
./build/mometal serve --model "$(hf download donedynamics/Qwen4-35B-A3B-MLX-4bit)" \
  --dflash "$(hf download incoai/Qwen4-35B-A3B-DFlash2)" \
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
├── tests/          # CTest regression & numerical-parity suite
├── lab/            # M4 Max results, benchmark scripts and chat UI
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
