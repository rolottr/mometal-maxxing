# Apple Neural Engine Prefill & Single-Copy ANE-Share

`mometal` offloads compute-bound prompt prefill to Apple's Neural Engine (ANE) while keeping latency-sensitive token generation on the Metal GPU.

## Two ANE Modes

### 1. SIP-Safe CoreML ANE Prefill (Default on Qwen4 & SIP-Enabled Macs)
- Works out of the box with macOS **SIP enabled**.
- On first run, `mometal` natively builds CoreML `.mlmodelc` packs in C++/ARM64 NEON (no Python required) into `~/.cache/mometal/ane/` and stamps every bundle with a 64-bit full-file integrity checksum (`mometal.sum`).
- Prefill pipelines GPU and ANE concurrently via zero-copy `IOSurface ↔ MTLBuffer` buffers and `MTLSharedEvent` fences:
  - **Qwen4-35B-A3B:** 3-slot two-phase schedule covering `L_in`, `L_sh`, and `L_out` projections (`f16` default, `--ane-tag i8` for int8), including full Loop-Aware ANE support for `--loop T=3`.
  - **Qwen3.8-27B:** Dense MLP prefill (`r256-c4d`, `--no-ane-share`; automatically enabled on Macs with `>= 36 GiB` RAM when SIP is on).
- Pass `--ane-models off` at any time to run pure GPU with zero ANE memory overhead.

### 2. Experimental Single-Copy ANE-Share (`--ane-share`, Qwen3.5 / Qwen3.8)
Naively pairing ANE prefill with Metal decode wires two copies of dense MLP weights (`~15.4 GiB` `.safetensors` + `~8.7 GiB` compiled ANE `model.hwx`). Single-copy ANE-Share eliminates the duplicate copy:

1. `mometal build-ane` quantizes dense MLP weights natively on CPU with ARM64 NEON into 4D `conv1x1` `.mlmodelc` packs (`r256-c4d`, 256 rows/dispatch).
2. At startup, `mometal` parses Apple's Mach-O (`0xbeefface`) `__KERN*` 16-chunk 4-bit weight layout inside `/Library/Caches/com.apple.aned/.../model.hwx`, verifies every byte bit-exact against `weight.bin` (cached in `.hwx_manifest`), and maps those pages read-only via `MAP_SHARED`.
3. Metal GPU decode kernels read directly from those shared physical pages (`G=8` layout), leaving duplicate `.safetensors` MLP weights unwired.

If any layer fails boot-time verification (or macOS SIP returns `EACCES`), `mometal` immediately falls back to SIP-safe CoreML ANE or pure GPU.

#### Enabling Single-Copy ANE-Share (requires SIP disabled)
```bash
sudo chmod -R +a "user:$USER allow list,search,read,readattr,readextattr,readsecurity,file_inherit,directory_inherit" /Library/Caches/com.apple.aned

# Verify readability (prints 0 when readable):
head -c1 "$(find /Library/Caches/com.apple.aned -name model.hwx | head -1)" >/dev/null; echo $?
```

## Cross-Chip M1–M5 4-Bit ANE Formats (Qwen3.8-27B)

WikiText-2 (`2,048` scored tokens, `KV8`, 64-layer `Qwen3.8-27B`, checkpoint `qwen38-pi-adapted-mlx4`; `lut4`/`nf4` layouts verified bit-exact across `h13g` M1 through `h17g` M5 via `ANECompiler.framework`):

| Format | Chips | 64-Layer `build-ane` | WT-2 PPL | Mean KL vs `exact_g64` | Top-1 | Top-5 |
|---|---|---:|---:|---:|---:|---:|
| `exact_g64` (GPU ref) | M1–M5 | — | **7.787** | `0.0000` | `100.00%` | `100.00%` |
| **`--format nf4`** | **M1–M3 (default), M4–M5** | **7.23 s** | **8.070** | **`0.0347`** | **`92.82%`** | **`99.85%`** |
| **`--format hf4`** | M4/M5+ (default) | **8.39 s** | `8.249` | `0.0550` | `89.75%` | `99.80%` |
| `--format lut4` | M1–M5 | `~7.5 s` | — | — | — | — |

On M1–M3, `ANECompiler` promotes linear `hf4` to 8-bit; `lut4` and per-linear Lloyd-Max `nf4` preserve true `0.503 B/wt` across M1–M5. Run `python3 scripts/probe_m_chip.py` to check local Metal 3.0, ANE architecture, and single-copy compatibility in ~30 seconds.

For a deeper technical write-up of single-copy ANE-Share, see [starmo.ai/reports/mometal-ane-share](https://starmo.ai/reports/mometal-ane-share).
