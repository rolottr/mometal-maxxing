# Qwen4 on M4 Max

This directory contains the benchmark tools, run logs and local chat UI for [mometal-maxxing](https://github.com/rolottr/mometal-maxxing). The engine is a fork of [tinjakr/mometal](https://github.com/tinjakr/mometal).

[Raw comparison logs](bench/results/comparison)

## Same checkpoint on the same Mac

Median decode tokens per second over three runs on an M4 Max with 64 GB unified memory. Each run uses the built-in 512-token prompt, 512 generated tokens, KV8, GPU prefill and the Donedynamics MLX 4-bit g32 checkpoint. The speculative runs use the same incoai DFlash 2 drafter. Loading and prefill are excluded.

| Engine | Hyper-connection mixers | Raw | DFlash 2 | Change in DFlash 2 |
|---|---|---:|---:|---:|
| [Upstream at fork point](https://github.com/tinjakr/mometal/tree/1d0bf89) | Incompatible | — | — | — |
| [First g32 support](https://github.com/rolottr/mometal-maxxing/tree/6b9c807) | BF16 | 127.51 | 227.98 | Baseline |
| [Current engine](https://github.com/rolottr/mometal-maxxing/tree/e266268) with `--hc-bits 16` | BF16 | 134.27 | 236.06 | +3.5% |
| Current engine with defaults | Q8 | **142.32** | **265.57** | **+16.5%** |

The original loader [stopped on a missing mixer scale tensor](bench/results/comparison/upstream.log). The first fork commit that loads these weights is the baseline. The BF16 row holds mixer precision fixed. The default row combines engine and precision changes. This test measures speed only.

### Published upstream results

[Upstream's own benchmarks](https://github.com/tinjakr/mometal/blob/1d0bf89/docs/benchmarks.md) used an M4 Max with 48 GiB, mlx-community 4-bit weights and a RadixArk drafter. They report **161–168 tok/s** raw, **231.4 tok/s** greedy on a C++ ring buffer and **2,387–2,482 tok/s** for 16k ANE prefill. Upstream's raw decode is faster in that configuration. Differences in prompts, weights, drafters and machines prevent a direct speedup claim.

## Run the comparison

From the engine checkout, install CMake and the Hugging Face CLI. Use an Apple Silicon Mac with Xcode developer tools. Set absolute model paths or download both checkpoints as shown.

```bash
export MODEL_DIR="$(hf download donedynamics/Qwen4-35B-A3B-MLX-4bit)"
export DRAFT_DIR="$(hf download incoai/Qwen4-35B-A3B-DFlash2 --revision c5a9152602aa9af9165e518f1df3aa09688217fe)"
work="$(mktemp -d)"
for rev in 1d0bf89 6b9c807 e266268; do
  git worktree add --detach "$work/$rev" "$rev"
  cmake -S "$work/$rev" -B "$work/$rev/build" -DCMAKE_BUILD_TYPE=Release
  cmake --build "$work/$rev/build" --target mometal -j 8
done
export EARLY_BIN="$work/6b9c807/build/mometal"
export CURRENT_BIN="$work/e266268/build/mometal"
bash lab/scripts/compare_g32.sh "$work/results"
```

The [runner](scripts/compare_g32.sh) alternates builds in fixed order. File names use `early`, `matched` and `default` for the three measured rows. To reproduce the separate compatibility check, run the following command in the same shell.

```bash
"$work/1d0bf89/build/mometal" bench --model "$MODEL_DIR" --ane-models off \
  --kv-bits 8 --no-dflash --mtp off --no-pld --prompt-tokens 512 --gen-tokens 512
```

## Editing, prefill and concurrency

These are individual measurements from separate runs. Acceptance rates depend on how much text can be reused.

| Workload | Result | Evidence |
|---|---:|---|
| C++ LRU cache, 512 output tokens | 310.5 tok/s | [HTTP smoke](bench/results/w3_final_smoke.json) |
| Code edit, 5,482 input tokens | 377.9 tok/s | [HTTP stress](bench/results/w3_final_stress.json) |
| Copy-32, 1,200 tokens, 99.6% draft acceptance | 848.7 tok/s | [Trace](bench/results/w3_final/g32_copy32.err) |
| 16,384-token GPU prefill | 1,946.6 tok/s | [GPU log](bench/results/w1_ane_batch/bench_16k_ane_off.log) |
| 16,384-token ANE + GPU prefill | 2,861.3 tok/s | [ANE log](bench/results/w1_ane_batch/bench_16k_ane_on.log) |
| Four greedy streams combined | 324.3 tok/s | [Server summary](bench/results/w3_final/summary.log) |

The separate 512-token [Copy-32 output](bench/results/w3_final/par_copy32.txt) matched the [ordinary decode](bench/results/w3_final/par_m1.txt) byte for byte. The [GPU reference check](bench/results/w3_final/ppl512.log) scored only 128 positions on one passage. Neither test establishes coding accuracy or equivalence to the full BF16 model.

## Validation and files

The [December 12 CTest run](bench/results/comparison/ctest.log) recorded 15 passes, 11 skipped tests and one failure. Four embedded shader checks failed in `test_v2_gpu_gates`. The offline Metal toolchain was unavailable, so this build compiled shaders at runtime.

- [Server launcher](scripts/serve_mometal.sh) and [local UI](scripts/serve_ui.py). Run from this directory after building the engine. The UI defaults to localhost port 8787.
- [Quantization tools](scripts/quant_qwen4.py), [bandwidth probe](bench/bw_probe.mm) and [profiling notes](bench/results/roofline_baseline.md).
- [Source patch](patches/mometal-feat-qwen4-g32.patch) from upstream `1d0bf89` through `e266268`, omitting README changes. The fork already includes it.
- [Original engineering plan](implementation_plan.md) and [archived results](bench/results). Historical gate scripts contain machine-specific paths and can stop local servers. Use the comparison runner above for new measurements.
