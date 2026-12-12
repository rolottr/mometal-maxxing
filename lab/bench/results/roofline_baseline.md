# Roofline Baseline: `feat/qwen4-g32` @ 8789756 (M4 Max, 468.7 GiB/s)

Measured 2026-12-10 with `:8089` stopped and the GPU quiet. Model: donedynamics Q4_g32 + Q8_HC + Q8 head, KV8, `--ane-models off`.

## Method
- Stage times come from `MOMETAL_QWEN4_PROFILE=1|2`. This split puts every stage in its own command buffer. A private profiling build (`vendor/mometal-prof`, branch `prof/roofline-bench-gate`, never merged) adds a hook that splits MoE into router / gate-up / down and reads back `idx` to count unique routed experts per layer.
- Normalization: subtract a 5.8 µs launch floor per cut (measured at M=1), then scale the remainder to the **unprofiled** GPU total (`MOMETAL_MTL4_FEEDBACK=1` and `MOMETAL_QWEN4_MTP_TRACE=1`). Expect about ±5–10% error per stage.
- Bytes: safetensors header inventory (`weight_inventory.txt`). Routed experts are 1.875 MiB each (gate+up 1.25, down 0.625). The verify MoE floor counts only the *unique* experts per layer, read once each.
- Raw logs are in `bench/results/roofline/` (`m1_*`, `df_*`, `copy_*`, `*.py`, `roofline_baseline.json`).

## End-to-end
| Mode | Result |
|---|---|
| Raw M=1 decode (512 ctx) | 7.01–7.18 ms wall, 6.70 ms GPU → **139–143 tok/s** |
| DFlash2 dyn horizon (bench text) | 259–260 tok/s, 3.20 tok/rnd, accept 56.1% |
| ContextCopy M=16 (2k code-copy edit) | **711 tok/s**, 15.37 tok/rnd, 21.97 ms/rnd wall |
| Prefill GPU | 512 tok: 1570–1630 tok/s; 2035 tok: 1910–1950 tok/s |
| ctest | 22/23 pass. `test_v2_gpu_gates` fails 4 `embedded_*_m30` metallib checks (pre-existing at 8789756: the build does not embed metallibs). 11 model tests are skipped because `MOMETAL_QWEN4_REF` is unset |

## Verify GPU ms vs M (unprofiled)
| M | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 16 |
|---|---|---|---|---|---|---|---|---|---|
| GPU ms | 6.70 | 8.56 | 9.52 | 10.31 | 11.01 | 11.71 | 12.54 | 13.12 | 20.76–21.77 |
| unique experts/layer | 8 | 12.4 | 16.0 | 19.0 | 22.5 | 26.2 | 29.6 | 31.7 | 50.6 |

Each extra verify row costs about **1.08 ms** between M=8 and M=16. MoE accounts for 0.59 of that, GDN 0.21, QSA 0.12, HC 0.11, head 0.04.

## Per-subsystem roofline (normalized ms | GiB read | GiB/s | % of byte floor)
| Subsystem | M=1 ms | GiB | GiB/s | %roof | M=16 ms | GiB | GiB/s | %roof | M=16 gap vs floor |
|---|---|---|---|---|---|---|---|---|---|
| MoE router (+shared gate/up at M>1) | 0.06 | 0.012 | 191 | 41% | 0.40 | 0.061 | 152 | 32% | +0.27 |
| MoE gate/up (routed + shared at M=1) | 0.98 | 0.440 | 450 | **96%** | 6.77 | 2.472 (uniq) | 365 | 78% | **+1.49** |
| MoE down + shared down + HC inject | 0.54 | 0.220 | 404 | 86% | 4.09 | 1.260 (uniq) | 308 | 66% | **+1.40** |
| HC mix (attn+mlp, Q8_HC down+up) | 1.21 | 0.398 | 329 | 70% | 2.35 | 0.398 | 170 | 36% | **+1.50** |
| GDN (30 L, incl. out-proj + inject) | 1.91 | 0.707 | 371 | 79% | 4.46 | 0.707 | 158 | 34% | **+2.95** |
| QSA attn (10 L, incl. inject) | 0.76 | 0.177 | 235 | 50% | 2.07 | 0.198 | 96 | 20% | **+1.65** |
| PLE | 0.04 | ~0 | n/a | n/a | 0.08 | ~0 | n/a | n/a | +0.08 |
| lm_head (Q8) + final HC | 1.20 | 0.541 | 451 | **96%** | 1.43 | 0.541 | 378 | 81% | +0.28 |
| tape commit | n/a | n/a | n/a | n/a | 0.12 | n/a | n/a | n/a | +0.12 |
| **GPU total** | **6.70** | 2.50 | 372 | **79.5%** | **21.77** | 5.64 | 259 | **55.3%** | **+9.7** |
| DFlash2 draft (per round, constant in M) | 0.965 GPU / 1.15 wall | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| Host/MTL4 gap | 0.31 ms/tok (4.4%) | n/a | n/a | n/a | 0.20 verify + 0.18 draft per round (~3%) | n/a | n/a | n/a | n/a |

## Findings
1. **M=1 is close to its byte floor (79.5%).** MoE gate/up and lm_head run at 96%. The only real lever left at M=1 is reading fewer bytes. The per-token reads are GDN 0.71 GiB, MoE 0.67, head 0.54 and HC 0.40. GDN weights + FP32 state are as large as the whole active MoE.
2. **The MoE dedup headroom at M=16 is about 3.2 ms, smaller than the brief assumed.** In the copy workload, 16 rows × 8 = 128 slots hit only 50.6 unique experts per layer (2.5× reuse). The SLC already absorbs about 45% of the duplicate reads: MoE takes 10.9 ms against the 8.1 ms unique-expert floor and the 20 ms that fully redundant reads would cost. Grouped MoE is worth about 15% of a verify pass. Most of that sits in down/sh_down (66%) and gate/up (78%).
3. **The non-MoE M-scaling is the larger and less obvious bottleneck.** At M=16, GDN (+2.95 ms over floor), QSA (+1.65) and HC mix (+1.50) together run **6.1 ms** over the floor, against 3.2 ms for MoE. GDN goes from 1.91 ms at M=1 to 4.46 at M=16. QSA, with only 10 layers, goes from 0.76 to 2.07. HC mix goes from 1.21 to 2.35. All three re-read their weights per row group, or are bound by compute and latency in the M=9..16 kernels.
4. **Spec math.** Extrapolating at 1.08 ms per row, M=24 costs about 30.4 ms and M=32 about 39 ms. Tree-24 beats M=16 only if it accepts more than 1.40× as many tokens per round. Cutting the per-row cost (finding 3 + grouped MoE) raises the payoff of every wider tree.
5. **Quant byte levers.** Measured at M=1: Q4_HC saves 0.19 GiB, about 0.4 ms (6%). Q3 MoE saves about 0.2 GiB at M=1 (0.45 ms) and about 1.2 GiB at M=16 (about 2.6 ms). A smaller or BitScreen head for verify would recover part of the 1.2 ms head.
