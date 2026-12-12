# `qwen4-m4-maxxing` — Ecosystem Recon & Engineering Plan

> **Adversarial Review Status:** **CLEAR** (4 rounds with **Fable 5.2 High** — all structural blockers, bandwidth/memory math, tape/rollback invariants, and final patches P1–P3 resolved).

---

## 1. Ground-Truth Scouting Summary (Dec 9, 2026)

We directly inspected **11 open-source repositories** (READMEs, source layouts, benchmark reports, quality panels, and raw `LICENSE` files) plus `Qwen/Qwen4-35B-A3B/config.json`.

### Key Corrections to the ChatGPT Thread
1. **Do NOT fork `antirez/ds4`.** `ds4` is built first for DeepSeek V4 / GLM 5.x, requires custom project GGUFs, lacks DFlash 2, and reports only `69.2` raw / `105` MTP tok/s on M5 Max — well behind dedicated Qwen4 Apple Silicon engines.
2. **Community favorites & actual Apple Silicon leaders missed/understated by ChatGPT**:
   - **`jundot/omlx`** (25.2k stars, Apache-2.0) + **`oldjiang12/omlx-qwen4-dflash2-turbo`**: Mainstream Mac daily driver; V3 patches uncovered a huge `presence_penalty` async-predraft stall (`437 ms → 16 ms`), fused DFlash 2 QKV, and `ContextCopy V2`. Capped by Python/MLX dispatch floor.
   - **`incoai/splash`** (3.7k stars, Apache-2.0): Cleanest production C++/Metal engine supporting **both Unsloth GGUF & MLX**, DFlash 2, continuous batching, SSD KV/PLE caches, and OpenAI + Anthropic APIs. *(Requires M3+ & macOS 26.4+; uses private ANE framework.)*
   - **`tinjakr/mometal`** (34 stars, MIT): Zero-Python C++20/Obj-C++/Metal + SIP-safe CoreML ANE engine reporting the highest M4 Max single-stream speeds (`161–168` raw, `231–235` greedy code, `225–227` sampled, `2,606` ANE prefill), with `DynHorizon`, `BitScreen`, and GPU sampled candidate compaction. *(Single-stream serialized server; MLX safetensors only.)*
   - **`loopai-hq/pulsar`** (20 stars, Apache-2.0 + `NOTICE`): Fork of Splash with 4 Qwen4 Metal fusions (`1.11×` per agent request on M5 Max). **Not a fork base**: public repo only holds Splash 1.3.0 / Pulsar 1.1.4 source; Qwen4 support and the 4 fusions ship only in the prebuilt 1.3.1 binary — making it a valuable Phase 0 benchmark target to price Phase 4 upfront.
   - **`Incept5-AI/inferd`** (93 stars, Apache-2.0): Native C++/Metal multi-agent fleet leader (up to 512 agents on M5 Ultra) with strict KL discipline; explicitly trades single-stream speed for fleet scale.
   - **`zouyee/dmlx`** (63 stars, Apache-2.0): Zig + `mlx-c` + custom Metal + 3-engine ANE + 12-thread `pread` PLE (`159.13` tok/s GMean *with DFlash 2* on M4 Pro 48 GB in `7.6–8.6 GB` RSS).
   - **`ashhart/TensorFold`** (2.7k stars, Apache-2.0), **`chenwainuo/qwen4_fast`** (89 stars, Apache-2.0, CUDA-first + 16 GB Mac Metal port), **`ddalcu/mote`** (64 stars, MIT, ~10k LOC Zig study engine), **`qwegnai/qwegn`** (13 stars, Swift/Metal 4 M5 NAX).
3. **The MLX 4-bit quality cliff (`KL = 0.36`) is a conversion bug, not an affine 4-bit limit**:
   - `inferd` proved `mlx-community/Qwen4-35B-A3B-4bit` sits at `KL = 0.36` vs Unsloth `UD-IQ4_XS` (`KL = 0.040`).
   - `devrim-1283/qwen-mlx-builds` (`donedynamics/Qwen4-35B-A3B-MLX-4bit`, Apache-2.0) proved the culprit is 4-bit quantization of the tiny **4-stream HyperConnection mixers** (uniform 4-bit g64 raises PPL from `8.913` BF16 → `11.945`). Keeping **HC mixers in BF16** (`9.361`), **embeddings + `lm_head` at 8-bit** (`9.201`), and **group size 32** recovers PPL to **`8.926`** — nearly indistinguishable from BF16!

---

## 2. Product Priority & Hardware Constraints

- **Product Priority (Fixed Upfront):**
  1. **Priority 1 (Primary)**: Fastest single-stream coding & code-editing throughput (`tok/s`) and low TTFT for **Qwen4-35B-A3B** on **Mac Studio M4 Max 64 GB** at **low-KL quality** (matching Unsloth `UD-IQ4_XS` / calibrated MLX g32).
  2. **Priority 2 (Secondary, Probe-Gated)**: Strong multi-agent concurrency (**2–8 concurrent local coding agents** at 16k context with `0 GiB` macOS swap and fast prefix reuse), without compromising Priority 1.
- **Hardware Discipline:**
  - **Target & Benchmark Machine**: **Mac Studio M4 Max 64 GB** (40-core GPU, `546 GB/s` = `508.5 GiB/s` theoretical DRAM bandwidth). **Hard prerequisite**: confirm SSH/remote build & run access to the M4 Max 64 GB before Phase 0 starts.
  - **Current Local Dev Machine**: **Apple M2 Pro 32 GB** (16-core GPU). Used strictly for editing, static analysis, and build/unit checks — NEVER for M4 Max perf numbers, memory-fit claims, or FP16/BF16 parity sign-off. *(Verify `simdgroup_bfloat8x8` Metal Shading Language support across Apple9 M3/M4 vs Apple8 M2 in Xcode 26 during Phase 0.)*

---

## 3. Exact Model Constants, Byte Model & Verified Licenses

### Exact `Qwen/Qwen4-35B-A3B` Constants (`config.json`, strict binary `GiB`/`MiB`)
- **Layers**: `40` total (`full_attention_interval = 4` → **30 Gated DeltaNet (GDN)** + **10 QSA sparse attention**).
- **Hidden / Vocab**: `hidden_size = 2048`, `vocab_size = 248,320`, `hc_count = 4`, `ple_layer_ids = [2]` (layer index 1).
- **GDN state (exact)**: `32` value heads × `128` key dim × `128` value dim × `4 B` (FP32) = **`2.00 MiB/layer`** → `60.0 MiB` recurrent matrix + `~1.8 MiB` 4-tap conv1d window (`30 × 4 × 8192 × 2 B`) = **`~62 MiB/slot`**.
- **QSA KV8 cache (exact)**: `10` layers × `2` KV heads × `256` head dim × `2` (K+V) × `~1.03 B` = **`10.3 KiB/token`** (+ `~1.7 KiB/token` QSA indexer keys ≈ **`12.0 KiB/token`**). With `indexer_budget = 2048`, each stream attends to at most **`min(ctx, 2048)`** KV tokens (`<= 20.6 MiB/stream`) plus compressed indexer keys (`<= ~27.2 MiB/stream` at 16k).
  - `1 × 16k` KV8 = **`192 MiB`** (`0.188 GiB`); **`8 × 16k` active KV8 = `1.50 GiB`** total (before Radix prefix sharing).
- **MoE & Dense Weights**: `256` routed experts (`top-8` active), `moe_intermediate_size = 512`, `shared_expert_intermediate_size = 512`.
  - 1 routed expert (`3.146M` params): **`1.69 MiB`** at g64 (`4.5 bpw`) or **`1.875 MiB`** at g32 (`5.0 bpw`).
  - All `10,240` routed experts (`32.21B` params): **`18.75 GiB`** (`20.13 GB`) at g32.
  - Dense + shared experts (`~1.6B` params, g32 + BF16 HC): **`~0.98 GiB`**.
  - `lm_head` (`508.6M` params): **`0.503 GiB`** at 8-bit g32 (`0.266 GiB` at 4-bit g64).
  - PLE 3-gram table (`IQ4_NL` / 4-bit): **`~10.73 GiB`** (`~11.52 GB`).

### Complete Bandwidth & Compute Model (`440 GB/s = 409.8 GiB/s` sustained M4 Max BW)
```text
GiB_step(B, M, ctx) =
    shared_dense_GiB                                        (~0.98 GiB)
  + lm_head_GiB                                             (~0.50 GiB at 8-bit, read once per verify pass)
  + sum_{l=0..39} E_l(B, M) * expert_GiB                    (320 experts @ B=1,M=1 -> 0.59 GiB; ~35..57.5*40 @ B=8,M=1 -> 2.56..4.21 GiB)
  + sum_{i=1..B} [min(ctx_i, 2048)*10.3 KiB + ctx_i*1.7 KiB] (QSA KV + indexer; ~0.045 GiB @ 1×16k, ~0.36 GiB @ 8×16k)
  + B * 0.117 GiB                                           (GDN FP32 state read+write via alternating double buffer: 2 * 60 MiB/stream)
  + drafter_GiB(B)                                          (~0.80 GiB for 8-bit DFlash 2 per draft round — shares GPU DRAM BW!)
```
- **M=1, B=1, ctx=2k (Track A g32 + 8-bit `lm_head`, no drafter)**: `~2.21–2.36 GiB/step` → at `409.8 GiB/s`, theoretical ceiling ≈ **`174–185 tok/s`**, practical (~85%) ≈ **`148–157 tok/s`**.
- **B=8, M=1, ctx=16k (no drafter)**: `5.34–6.99 GiB/step` → at `391.2 GiB/s` (`420 GB/s`), theoretical aggregate ceiling ≈ **`448–586 tok/s`** (subject to Phase 0 empirical `E_l(B,M)` and compute crossover up to `128` rows).
- **Prefill Compute**: `2,000 tok/s` at `~3.0B` active params needs **`~12 TFLOP/s`** sustained matrix compute; GPU prefill targets are gated on Phase 0's measured sustained GPU TFLOP/s.
- **Drafter Bandwidth**: Async GPU `predraft` hides CPU/host-sync and dispatch bubbles, **NOT** DRAM bandwidth (~0.80 GiB DFlash 2 read still shares GPU DRAM BW).

### Verified Licenses (All Clear)
- **HF Checkpoints**: `Qwen/Qwen4-35B-A3B`, `RadixArk/Qwen4-35B-A3B-Dflash2`, `donedynamics/Qwen4-35B-A3B-MLX-4bit`, `unsloth/Qwen4-35B-A3B-GGUF`, `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` — **all verified Apache-2.0**.
- **Codebases**: `tinjakr/mometal` (**MIT**), `ddalcu/mote` (**MIT**), `incoai/splash` (**Apache-2.0**), `loopai-hq/pulsar` (**Apache-2.0** + `NOTICE`, no anti-benchmarking clause), `Incept5-AI/inferd` (**Apache-2.0**), `jundot/omlx` (**Apache-2.0**).
- **Private API Rule**: `incoai/splash` uses the private `AppleNeuralEngine` framework; if `splash` is selected, default to GPU prefill (`--disable-ane`) or replace with our SIP-safe CoreML export pipeline.

---

## 4. Phased Implementation Plan

### Phase 0: Ground-Truth Benchmarks, Cloud BF16 Reference & Permanent Base Selection (8–12 days)
**Goal:** Replace every README claim with controlled M4 Max measurements, calibrate exact KL + router overlap, and select a **permanent** fork base.

1. **Cloud BF16 Reference Logits, Noise Floor & MoE Router Trace (2 days, ~$5–$10 cloud GPU)**:
   - Run official `Qwen/Qwen4-35B-A3B` (BF16, `103 GB`) on a rented 2×H100 / 1×B200 with a **pinned tokenizer + chat template** over a **64-sequence calibration corpus**:
     - `48 × 2,048` tokens (C++/Python/TS coding, multi-hunk git diffs, math/reasoning, JSON tool calls)
     - `12 × 16,384` tokens (real multi-file codebases + needle recall)
     - `4 × 32,768` tokens
   - Save `bench/ref_bf16_top128.bin` (SHA-256 pinned): top-128 FP32 logprobs **plus exact 129th residual tail bucket `p_tail = 1 - sum(p_{1..128})`**.
   - **Calibrate noise floor & cross-evaluator bias**: Run a 4-sequence BF16 subset on **cloud CPU** vs cloud GPU for the BF16 numeric noise floor, and run one quantized checkpoint through both `mlx-lm` and `llama.cpp`/`splash` to bound evaluator bias.
   - Simultaneously dump exact **40-layer MoE router selections** to compute empirical `E_l(B, M)` over the full **`B ∈ {1,2,4,8} × M ∈ {1,2,4,8,15}`** grid.
2. **Quantization KL Audit (2 days)**:
   - Measure top-128+tail KL on `2k`, `16k`, and `32k` splits for `mlx-community/4bit`, `donedynamics/MLX-4bit` (`g32` + BF16 HC + Q8 `lm_head`/embed), `mlx-community/oQ4e-mtp` (+ `oQ6e` upper bound), and `unsloth/UD-IQ4_XS` / `UD-Q4_K_M`.
   - Apply the minimal `g32` + Q8 `lm_head` loader patch to a local `mometal` branch (if needed) so both `mometal` and `splash` can run shared `KL_ok` MLX checkpoints directly in Step 3.
3. **Controlled Head-to-Head Engine Baseline on M4 Max 64 GB (3–4 days)**:
   - Interleaved 5-run benchmarks (fresh warm server, AC power, thermal telemetry, `phys_footprint` + Metal wired + macOS swap) across the explicit **Engine-to-Checkpoint Matrix**:

| Engine | Checkpoints Tested in Phase 0 | Role |
|---|---|---|
| `tinjakr/mometal` | `donedynamics/MLX-4bit` (with loader patch), `oQ4e-mtp`, `mlx-community/4bit` (ref only) | Single-stream C++/Metal + CoreML ANE candidate |
| `incoai/splash` (`1.7.6+`) | `unsloth/UD-IQ4_XS`, `unsloth/UD-Q4_K_M`, `donedynamics/MLX-4bit`, `oQ4e-mtp` | Multi-format + continuous-batching candidate |
| `loopai-hq/pulsar` (`1.3.1` binary) | Same checkpoint as `splash` (`MLX-4bit` / `UD-Q4_K_M`) | Upper-bound signal for Phase 4 kernel + draft tuning |
| `Incept5-AI/inferd` | `unsloth/UD-IQ4_XS`, `donedynamics/MLX-4bit` | Multi-agent fleet + KL-discipline reference |
| `jundot/omlx` (+ V3 turbo patches) | `oQ4e-mtp`, `donedynamics/MLX-4bit` | Community daily-driver baseline |
| `llama.cpp` (Metal) | `unsloth/UD-IQ4_XS`, `unsloth/UD-Q4_K_M` | Mainstream GGUF baseline |

   - Workloads (explicit context): Raw `M=1` (`ctx=2k, 16k`); speculative coding (`T=0` & `T=0.7, p=0.95, pp=1.5`, `ctx=2k, 16k`); multi-hunk editing (`ctx=2k, 16k`); prose; prefill (`4k, 16k`, GPU vs ANE); concurrency (`B=4, 8` at `ctx=16k`).
4. **M4 Max Bandwidth & Compute Crossover Probe (`bench/bw_probe.mm`, 1–2 days)**:
   - Measure sustained `BW_real` (`GiB/s`), sustained GPU BF16/FP16 prefill TFLOP/s (checking the `12 TFLOP/s` requirement for 2,000 tok/s prefill), and the **compute-bound crossover** across `M*B ∈ {1, 8, 16, 32, 64, 128}` rows (`B=8, M=15 = 120` rows).

#### Phase 0 Decision Gate (Symmetric, Mutually Exclusive, Permanent)
```text
KL_floor   := KL(unsloth/UD-IQ4_XS) on the 64-seq top-128+tail estimator
KL_ok(c)   := KL(c) <= KL_floor + 0.010 across ALL splits (2k, 16k, 32k)

S_splash   := max over KL_ok(c) of splash  B=1 speculative coding tok/s (T=0, geo-mean of ctx=2k & 16k)
S_mometal  := max over KL_ok(c) of mometal B=1 speculative coding tok/s (T=0, geo-mean of ctx=2k & 16k; 0 if none loads)

Batch_viable := (splash measured B=8, ctx=16k aggregate tok/s >= 1.50 * max(S_splash, S_mometal))
             OR (probe theoretical B=8, ctx=16k ceiling       >= 2.00 * max(S_splash, S_mometal))

Select permanent base:
  - Branch 2 (fork tinjakr/mometal, MIT)      iff S_mometal > S_splash / 0.90
  - Branch 1 (fork incoai/splash, Apache-2.0) iff S_splash  > S_mometal / 0.90
  - Otherwise (within 10% at B=1):
      Branch 1 (splash) iff Batch_viable, else Branch 2 (mometal)

Q_win := the KL_ok checkpoint that produced the winning base's S
```
*(Note: `Incept5-AI/inferd` is chosen only if Priority 1 is explicitly overridden in favor of 16–64+ concurrent agents.)*

**Phase 0 Exit Criteria:** `ref_bf16_top128.bin` pinned, noise floor & cross-evaluator bias logged, all 6 engines benchmarked on shared `KL_ok` checkpoints, `BW_real` / TFLOP/s / `E_l(B,M)` logged, and permanent base + `Q_win` locked.

---

### Phase 1: Quality-Verified Weight Path & Reproducible ANE Pipeline (4–6 days)
- **Native Checkpoint Path (Zero Lossy Repacking)**: Load `Q_win` directly via native kernels (no non-uniform `IQ4_XS` repacking into affine MLX 4-bit!).
- **DFlash 2 Drafter**: Pin `RadixArk/Qwen4-35B-A3B-Dflash2` at **8-bit** (`~0.80 GiB`) and fuse `project_qkv` (`concat([context, x])`, cutting 10 redundant weight reads/dispatches across 5 layers).
- **Deterministic ANE Export & 16k/32k KL Gate**: Build `scripts/export_ane.py` to compile SIP-safe CoreML ANE packs directly from `Q_win` (replacing Splash's private ANE client if Branch 1), SHA-256 locked to `Q_win`.
- **Exit Criteria:** `Q_win` passes `KL <= KL_floor + 0.010` on **`2k`, `16k`, and `32k` splits**; ANE prefill either passes `KL(ANE vs GPU) <= 1e-4` at `16k` & `32k` with `>= +15%` prefill speedup over GPU-only, or is disabled by default (`--disable-ane`) and its 3 GiB RAM line removed.

---

### Phase 2: Memory Architecture, Exact GDN+Conv1D+QSA Rollback & Prefix Pool (4–6 days)
1. **PLE (`Engram`) Residency — Safe Owned Buffer First, Conditional NVMe `PLEStore`**:
   - Avoid `mlock(mmap)` (`RLIMIT_MEMLOCK` + `SIGBUS` on file truncation/replace).
   - **Resident Mode (Default on 64 GB)**: Read `10.73 GiB` PLE via `pread()` at daemon boot into an owned, anonymous aligned allocation (zero `SIGBUS`, zero mid-decode page faults).
   - **Hybrid NVMe `PLEStore` (Triggered ONLY if memory approaches `iogpu.wired_limit_mb` / causes swap, or on 32 GB Macs)**: 12-thread `pread()` (`F_RDAHEAD=0`) + `2.0 GiB` lock-free hot-row RAM LRU cache (reclaims `~8.7 GiB`).
   - Handle unaligned safetensors offsets via page-aligned `mmap` base + `MTLBuffer` sub-offsets, splitting buffers strictly below `device.maxBufferLength`.
2. **Exact GDN + Conv1D + QSA + DFlash 2 Speculative Rollback (Zero OS COW)**:
   - **Pre-verify checkpoint (alternating double buffer — zero extra copy overhead)**: 1 per active slot (`62 MiB/slot`: `60 MiB` FP32 GDN matrix + `1.8 MiB` 4-tap conv1d window → `496 MiB` for 8 slots). On full accept (`k == M`), simply flip the active/checkpoint buffer pointers.
   - **Compact Speculative Update Tape (`M <= 15`)**: Record per position `t ∈ [1..M]` across all 30 GDN layers:
     - Delta-rule inputs `(k_t, v_t, β_t, g_t)`: `0.73 MiB/token`
     - Pre-conv1d input vectors `x_qkv_t` (`30 × 8192 × 2 B`): `0.47 MiB/token` (reconstructs exact 4-tap conv1d window from `[pre_verify_conv_window, x_qkv_1..k]`)
     - Total tape = **`1.20 MiB/token`** → `18.0 MiB/slot` at `M=15` → **`144 MiB` total** for 8 slots.
   - **Partial-Accept Commit (`k < M`)**: Run forward GDN+Conv1D commit kernel over positions `1..k` from the pre-verify checkpoint (**`~0.3–0.4 ms`**, bounded by `120 MiB` state R/W @ `409.8 GiB/s` = `0.29 ms` floor; zero projection/MoE recomputation).
   - **QSA KV, Indexer & DFlash 2 Context Truncation**: Rewind logical `seq_len = pre_verify_len + k` on both the target's paged QSA KV/indexer ring AND the DFlash 2 drafter's 5-layer context/KV cache (rejected slots `k+1..M` overwritten on next step — zero data copy).
3. **Capped Prefix Snapshot Pool & Realistic Warm TTFT**:
   - Snapshot `(62 MiB GDN+Conv1D state + QSA KV block refs)` every `S = 2,048` tokens AND at semantic turn/system boundaries.
   - **Hard RAM caps**: GDN snapshots capped at **`1.50 GiB`** (`24` snapshots, LRU spill to `MICACHE3` SSD); inactive-session cached QSA KV8 pool capped at **`3.00 GiB`** (~16 cached 16k prefixes in RAM before SSD spill).
   - **Warm TTFT Formula**: `TTFT = restore_ms + suffix_prefill_ms + first_decode_ms`.
     - RAM restore: `<= 15 ms`. SSD reload (16k = `62 MiB` GDN + `192 MiB` KV = `254 MiB` @ ~4 GB/s): **`~65 ms`** (estimate).
     - Small new suffix (`<= 25` tokens on RAM hit): sparse MoE touches ~140 experts/layer (~10–11 GiB ≈ ~27 ms estimate) + ~6 ms 1st decode + restore → **`~45–50 ms` estimated** (target `<= 60 ms`).
     - Worst-case mid-block miss (`2,047` tokens re-prefill): **`~0.80–1.05 s`** (estimate).
4. **Single-Accounting 64 GB M4 Max Memory Budget (`8 × 16k` Active Agents + Inactive Prefix Cache)**:

| Component | Account | Track A (`g32` MLX) | Track B (`UD-IQ4_XS` GGUF) |
|---|---|---:|---:|
| Core model weights (`40L` + `lm_head`) | Metal Wired | `20.23 GiB` | `17.50 GiB` |
| DFlash 2 drafter (`8-bit`) | Metal Wired | `0.80 GiB` | `0.80 GiB` |
| Active paged QSA KV8 (`8 × 16k` = `128k` tok, unshared worst case) | Metal Wired | `1.50 GiB` | `1.50 GiB` |
| Inactive-session cached QSA KV8 pool (hard LRU cap) | Metal Wired | `3.00 GiB` | `3.00 GiB` |
| GDN active (`496 MiB`) + alternating checkpoints (`496 MiB`) + tape (`144 MiB`) | Metal Wired | `1.11 GiB` | `1.11 GiB` |
| Metal scratch / prefill / activation arenas | Metal Wired | `3.00 GiB` | `3.00 GiB` |
| **Subtotal Metal GPU Wired** | **Metal Wired** | **`29.64 GiB`** | **`26.91 GiB`** |
| CoreML ANE compiled packs *(0 GiB if GPU-only)* | ANE / System RAM | `3.00 GiB` | `3.00 GiB` |
| PLE n-gram table (resident owned buffer / *or hybrid NVMe cache*) | CPU RSS | `10.73 GiB` *(2.0 GiB)* | `10.73 GiB` *(2.0 GiB)* |
| Prefix GDN snapshot pool (hard LRU cap = 24 snapshots) | CPU RSS | `1.50 GiB` | `1.50 GiB` |
| **Total Process Footprint (Resident PLE / Hybrid PLE)** | **Unified RAM** | **`44.87 GiB` / `36.14 GiB`** | **`42.14 GiB` / `33.41 GiB`** |
| **macOS & System Headroom (out of 64.00 GiB)** | **Free RAM** | **`19.13 GiB` / `27.86 GiB`** | **`21.86 GiB` / `30.59 GiB`** |

- **Cold Daemon Warmup**: Budget **5–12 s** one-time parallel load/pipeline warmup at daemon boot.
- **Exit Criteria:** `8 × 16k` stress test runs with `0 GiB` swap, `< 31 GiB` Metal wired, Tier D snapshot-restore parity `KL <= 1e-4`, and Tier B rollback parity passing over `2,048+` tokens (including forced partial accepts `k < M`).

---

### Phase 3: High-ROI Lossless Speculative Decoding Upgrades (5–7 days)
1. **Unlock Async GPU Predraft with `presence_penalty`**: Keep async DFlash 2 predraft active when `presence_penalty != 0` (`1.5` default), and A/B test applying `presence_penalty` to drafter logits too.
2. **Unify `DynHorizon` + GPU Candidate Compaction + `BitScreen` (Exact `q` Invariant)**:
   - Bayes-optimal dynamic verify width `M* ∈ [1..8]` to avoid MoE bandwidth waste on low-acceptance prose/sampled rounds.
   - Every draft mode supplies exact proposal probability `q(x)`: `BitScreen`/compacted head computes normalized `q(x)` over reranked support (`q=0` outside, exact residual `(p - q)_+`); `ContextCopy V2` sets `q(x_draft) = 1.0`, exact acceptance `min(1, p(x_draft))`, exact residual `p_res(x) ∝ max(0, p(x) - 1_{x=x_draft})`.
3. **`ContextCopy V2` (Diff-Aware Prompt Lookup)**: Preserve source cursor on rejection, re-anchor on 3-gram match within an 80-token lookahead window, widen verify up to `M=15` (bounded by our `144 MiB` GDN+Conv1D tape) when cursor-locked. *(Deferred out of v1: cross-request 64K suffix ring and 1-layer MTP fallback.)*
- **Exit Criteria:** **`>= +15%` coding tok/s** and **`>= +30%` multi-hunk editing tok/s** over the fastest same-KL unmodified Phase 0 baseline on M4 Max (`ctx=2k` & `16k`), passing Tier B & Tier C.

---

### Phase 4: Profiling-Driven M4 Max Metal Kernel Fusions (5–8 days)
Guided strictly by Phase 0 Pulsar delta + Metal System Trace profiles (clean first-principles implementations; skip any candidate `< 2%` of step time):
1. **Fold Qwen4 4-Stream HC Mix + MoE Combine** into adjacent kernels (`~80` fewer dispatches/step).
2. **4-Way Split GDN Head Update** across threadgroups for low-batch decode/verify (`M=1..8`).
3. **Register-Direct Cooperative-RHS MoE GEMM** (`M=4, 8, 16`) eliminating threadgroup staging barriers.
4. **Wide Staged BF16 RMSNorm** + M4 Max 40-core tile/split-K tuning (`simdgroup_bfloat8x8`).
- **Exit Criteria:** Each merged fusion proves **95% bootstrap CI lower bound > +1.5%** step-time reduction on interleaved M4 Max runs AND passes Tier A invariance.

---

### Phase 5: Multi-Agent Serving & Coding-Agent API Polish (3–6 days)
- **If Branch 1 (`splash` base)**: Tune `B=1` fast path (`<= 1%` overhead) and adaptive `M*(B)` scaling (`B = 1..8`).
- **If Branch 2 (`mometal` base)**: Lightweight step-level round-robin / preemptive scheduling (1–2 days, zero engine rewrite).
- **API Scope**: OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, and `/v1/responses` (verified against **Codex CLI**, OpenCode, Claude Code, Pi), with SSE streaming, tool calls, `reasoning_effort`, and clean cancellation.
- **Exit Criteria:** 8 concurrent coding-agent sessions at `ctx=16k` complete 3 turns with `0` errors, `0 GiB` swap, `<= 1%` `B=1` regression, and (if Branch 1) `>= 1.50×` measured aggregate tok/s over single-stream.

---

### Phase 6: Disciplined Autoresearch Loop (Optional, Post-Phase 4)
Only activate while profiling shows `>= 5%` headroom below M4 Max hardware limits:
- Paired interleaved A/B (`N >= 10` trials/prompt) on tuning + **strictly held-out** prompts; merge only when **95% bootstrap CI lower bound > +2.0%** on held-out prompts at matched GPU temperature/power.
- **Frozen-Baseline Anti-Ratchet Gate**: `KL_candidate <= KL_phase1_frozen + 5e-4` (never rolling).

---

## 5. Bulletproof Multi-Tier Parity & Quality Gates

1. **Tier A — Kernel / Fusion Invariance (`4,096` positions, same `B` and `M`)**:
   - **Per-kernel check**: `<= 2 ULP` in native output dtype for associative-preserving kernels, OR relative error bound scaled to `Σ|a_i · b_i|` (`<= 1e-4` FP32 / `<= 5e-3` BF16) for sum-order-changing kernels (e.g., split-K).
   - **Full-model check**: `top-1 agreement >= 99.8%`, **zero flips where `(logit_1 - logit_2) > 0.05` nats**, and `ΔKL <= 1e-4`.
2. **Tier B — Speculative Greedy Parity (`>= 2,048` generated tokens × 4 prompts)**:
   - **Exact Recorded-Schedule Fresh Replay**: Record `(M_t, k_t, rejected_draft_tokens)` per step during speculative decode; replay through a **fresh, non-speculated engine reproducing the exact verify shapes `M_t`** → MUST match **100% token-for-token** (catches any GDN, Conv1D, QSA KV, or DFlash 2 rollback bug).
   - **Cross-Width `M=1` Check**: Replay through fresh `M=1` teacher forcing → **zero flips where `(logit_1 - logit_2) > 0.10` nats** and `KL <= 1e-3`.
3. **Tier C — Sampled Speculative Distribution Exactness**:
   - Select 5 prefixes (`T=0.7, top_p=0.95` and `T=0.7, pp=1.5`) including **power-test prefixes with measured `TVD(p, q) >= 0.15`**.
   - Define reference **`p_j`** using an independent reference sampler applied to **raw logits from the same verify pass** with the exact penalty state after `x_1..x_{j-1}` (eliminating cross-width GEMM drift confounding).
   - Draw **`N = 50,000` independent samples per prefix** for BOTH **position 1** AND **positions `2..M` after a forced accepted prefix**.
   - Test both **`G` statistic** and **`TVD`** against **Monte Carlo multinomial null simulations** of `p_j` at `N = 50,000` using family-wise percentile **`1 - 0.01 / n_tests`** (controlling false failure rate `< 1%` across all tests and handling low-count tail cells accurately).
   - **Mutant Power Proof**: Verify the harness reliably FAILS (`p < 1e-6`) on a known-bad mutant (sampling from `p` instead of exact residual `(p - q)_+` on rejection).
4. **Tier D — Cache & ANE Handoff Parity**:
   - **Prefix Cache**: Snapshot restore + suffix prefill vs fresh full prefill at `4k` and `16k` must pass `KL <= 1e-4` and **zero flips with margin `> 0.05` nats**.
   - **ANE Prefill**: `ANE-prefill -> GPU-decode` vs `GPU-prefill -> GPU-decode` on `16k` and `32k` splits must pass `KL <= 1e-4` and `top-1 >= 99.5%`.
   - **Global Quality**: Against immutable `bench/ref_bf16_top128.bin` (64 sequences, `2k` + `16k` + `32k`, 129th tail bucket), default preset maintains `KL <= KL_floor + 0.010` and `<= KL_phase1_frozen + 5e-4`.

---

## 6. Provisional Targets (M4 Max 64 GB — Finalized at Phase 0 Gate)

| Metric (Explicit Context) | Track A: Calibrated MLX (`g32` + BF16 HC + Q8 `lm_head`) | Track B: Unsloth GGUF (`UD-IQ4_XS` / `UD-Q4_K_M`) | Verification Gate |
|---|---|---|---|
| Quality (`64`-seq `2k`+`16k`+`32k` top-128+tail KL) | `<= KL_floor + 0.010` | `KL_floor` (`UD-IQ4_XS`) / lower (`UD-Q4_K_M`) | Against `ref_bf16_top128.bin` |
| Raw `M=1` Decode (`ctx=2k` / `ctx=16k`) | `>= 82%` of measured `BW_real / GiB_step(1,1,ctx)` | `>= 80%` of measured `BW_real / GiB_step(1,1,ctx)` | Phase 0 `bw_probe` ceiling |
| Speculative Coding (`T=0` & `T=0.7, pp=1.5`, `ctx=2k` / `16k`) | **`>= 1.15×`** fastest Phase 0 unmodified same-KL baseline | **`>= 1.15×`** fastest Phase 0 unmodified same-KL baseline | Tier B + Tier C (`N=50k` + mutant) |
| Multi-Hunk Editing (`ContextCopy V2`, `ctx=2k` / `16k`) | **`>= 1.30×`** fastest Phase 0 unmodified edit baseline | **`>= 1.30×`** fastest Phase 0 unmodified edit baseline | Real multi-hunk repo diffs |
| Prefill (`4k` / `16k`) | GPU: conditional on Phase 0 TFLOP/s probe (`>= 2,000` if `>= 12 TFLOP/s`); ANE: `>= 2,600` if passing 16k+ KL | Same | Tier D `16k`/`32k` ANE->GPU KL `<= 1e-4` |
| Warm Cached TTFT (`16k` cached prefix) | `<= 15 ms` RAM / `~65 ms` est. SSD restore + suffix prefill + 1st decode (`<= 60 ms` target for `<= 25` new tok on RAM hit; `0.80–1.05 s` est. mid-block miss) | Same | Tier D cache parity |
| `8 × 16k` Concurrent Agents | Branch 1 (`splash`): `>= 1.50×` single-stream aggregate; Branch 2 (`mometal`): fair step-interleaved | Same | `0 GiB` macOS swap, `< 31 GiB` Metal wired |
