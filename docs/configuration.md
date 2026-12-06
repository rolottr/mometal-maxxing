# CLI, HTTP API & Configuration Reference

## Subcommands

```bash
mometal serve     [<model>] [options]   # OpenAI + Anthropic HTTP server
mometal run       [<model>] -p <text>   # One-shot generation
mometal chat      [<model>] [options]   # Interactive terminal chat
mometal bench     [<model>] [options]   # Prefill & decode benchmark
mometal eval-ppl  [<model>] --tokens-file <csv> [--prefix-len 256] [--save-ref | --eval-ref]
mometal verify    [<model>] --tokens 1,2,3 [--top 10]
mometal build-ane [<model>] [--out <dir>] [--format auto|hf4|lut4|nf4|f16|i8]
mometal --version | --help
```

`<model>` accepts a local directory, a locally cached HuggingFace `org/repo` (`$HF_HUB_CACHE` / `~/.cache/huggingface/hub` / `~/models`), or a short alias (`qwen4`, `qwen3.8`). It can be passed positionally or via `-m` / `--model`.

## CLI Flags

| Flag | Description |
|---|---|
| `-m, --model <spec>` | Local model directory, cached HF `org/repo`, or alias (`qwen4`, `qwen3.8`) |
| `--model-name <id>` | Model ID returned by `/v1/models` (default: repo name for HF snapshots, else directory basename) |
| `--host <addr>` / `--port <N>` | Bind address and port for `serve` (default: `127.0.0.1:8089`) |
| `--max-tokens <N>` (`-n`) | Maximum tokens to generate in `run`/`chat` (default: `256`) |
| `--max-seq <N>` | Maximum full-attention KV capacity (default: `1048576` Qwen4, `8192` Qwen3.8; lazy Radix slabs) |
| `--kv-bits 16\|8\|4` | Full-attention KV cache precision (default: `8`) |
| `--sparse-kv-budget <N>` | Opt-in Quest block-sparse decode budget (`0` = exact dense, e.g. `8192` or `12288`) |
| `--temp <T>` | Sampling temperature; `0` = greedy (default: `0.0`) |
| `--top-k <K>` / `--top-p <P>` | Top-k cutoff (default: `20`) and nucleus top-p (default: `0.95`) |
| `--presence-penalty <P>` | Presence penalty (default: `0.0`) |
| `--seed <N>` | Deterministic RNG seed for stochastic sampling (default: `42`) |
| `--effort <level>` | Reasoning effort: `none\|minimal\|low\|medium\|high\|xhigh` (also acts as default for OpenAI requests in `serve`) |
| `--system <text>` / `--raw` | System prompt or skip chat template in `run`/`chat` |
| `--dflash [auto\|off\|spec]` | DFlash 2 drafter (default: `auto`; `--no-dflash` falls back to 1-layer MTP) |
| `--mtp [auto\|off\|dir]` | Built-in MTP speculative decoding (`--mtp off` disables speculation) |
| `--mtp-depth <N>` | Speculative draft depth (default: auto) |
| `--no-pld` / `--suffix-dir <dir>` | Disable or feed SuffixCache / Wide-DAG prompt-lookup drafting (repeatable) |
| `--loop [auto\|off\|spec]` | Qwen4 recurrent-depth loop adapter (`--loop` discovers `sliderforthewin/Looped-Qwen4-35B-A3B`) |
| `--loop-depth <N>` | Qwen4 loop passes `T` (default: adapter default `3`; `2` = 56 visits; `1` disables looping) |
| `--loop-cd-omega <F>` / `--loop-cd-ref` | Qwen4 `LoopCD-Hidden` extrapolation weight and reference pass (`first\|prev`) |
| `--edit <path>` / `--edit-scale <F>` | Qwen4 exact FP32 runtime rank-r output projection and strength override |
| `--ane-models <dir\|auto\|off>` | ANE `.mlmodelc` directory (`off` forces pure GPU) |
| `--ane-share` / `--no-ane-share` | Enable/disable single-copy ANE-Share (Qwen3.5/3.8) |
| `--ane-tag <tag>` / `--ane-rows <N>` | ANE pack format (`f16`/`i8` Qwen4; `nf4`/`hf4`/`lut4` Qwen3.8) and rows/dispatch (`96..512`, default `256`) |
| `--cache-dir <dir>` | Enable checksummed disk-backed `MICACHE3` prefix cache |
| `--max-disk-cache-gb <N>` | Disk prefix cache cap in GiB (default: `6`; `0` = unlimited) |
| `--min-cache-tokens <N>` | Minimum tokens before saving a `.micache` checkpoint to SSD (default: `1024`) |
| `--cors-origin <origin>` | Extra allowed browser origin, or `*` (`localhost` origins are always allowed) |
| `--api-key <key>` | Require `Authorization: Bearer <key>` or `x-api-key: <key>` (default: `$MOMETAL_API_KEY`) |
| `--no-keep-warm` | Disable periodic idle GPU/ANE keep-warm pings in `serve` |
| `--synthetic` | Use uniform random token IDs in `mometal bench` |

## HTTP API (`mometal serve`)

| Endpoint | Description |
|---|---|
| `POST /v1/chat/completions` | OpenAI-compatible chat completions (streaming SSE + non-streaming, tools, `reasoning_content`, `reasoning_effort`, vision) |
| `POST /v1/completions` | OpenAI-compatible text completions |
| `GET /v1/models` | Lists the active model (`--model-name` or auto-detected repo name) |
| `POST /v1/messages` | Native Anthropic Messages API (`thinking`, `tool_use`/`tool_result`, `cache_control`, vision, SSE) |
| `POST /v1/messages/count_tokens` | Exact token count for Anthropic message payloads (`~0.4–0.5 ms`) |
| `POST /v1/messages/prewarm` · `/v1/prewarm` | Preemptible background prefix pre-prefill (`~24 ms` preemption) |
| `GET /health` | Health check and active model metadata |

Note: `mometal serve` is single-lane (optimized for low-latency local/agentic use with mid-prefill disconnect cancellation and prefix salvage).

## Environment Variables

### User-Facing
- `MOMETAL_API_KEY`: Default API key for `mometal serve` when `--api-key` is omitted.
- `MOMETAL_DFLASH_CACHE_DIR`: Extra search directory for `--dflash auto`.
- `MOMETAL_PSO_CACHE_DIR`: Override persistent `MTLBinaryArchive` shader cache directory.
- `MOMETAL_DISABLE_METAL4=1`: Disable M5 (`Apple10`) Metal 4 matmul backend to fall back to Metal 3.0.
- `MOMETAL_STRICT_MATH=1`: Compile Metal kernels with `MTLMathModeSafe` instead of relaxed math.
- `MI_ALLOW_LOCAL_IMAGE_PATHS=1`: Allow loading local filesystem image paths in multimodal API requests (`data:` base64 URIs always work).
- `HF_HUB_CACHE` / `HF_HOME`: Respected when resolving `org/repo` model specs.

### Profiling, Debugging & Reference Tests
- `MOMETAL_PROFILE=1`: Per-stage timing diagnostics on Qwen3.8/Inkling.
- `MOMETAL_QWEN4_PROFILE=1` (or `2` for verify rounds): Per-stage GPU timing for Qwen4.
- `MOMETAL_QWEN4_CHUNK=N`: Cap Qwen4 prefill chunk size (default `2048`).
- `MOMETAL_QWEN4_DF_VOCAB=N` / `MOMETAL_QWEN4_DF_HEAD=q4|bitscreen|auto`: Override DFlash 2 draft vocab size (`0` = full 248k) or head mode.
- `MOMETAL_QWEN4_DYN_M=0`: Disable `DynHorizon` dynamic verify width (force fixed `M=8`) for A/B testing.
- `MOMETAL_QWEN4_BKEYS_F32=1`: Keep QSA block keys in FP32 instead of FP16.
- `MOMETAL_QWEN4_MTP_TAU` / `TAU2` / `HEAD` / `BS_VOCAB` / `TRACE`: Qwen4 1-layer MTP tuning and per-round trace.
- `MOMETAL_QWEN4_DUMP=/dir` / `DUMP_LAYERS` / `DUMP_LAST`: Dump forward logits and per-layer activations for numerical parity checks.
- `MOMETAL_QWEN4_REF=/path` / `MOMETAL_QWEN4_QSA_REF=/path`: Enable real-model `mlx-lm` FP32 reference checks in `ctest`.
