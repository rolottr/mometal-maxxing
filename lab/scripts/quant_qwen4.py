#!/usr/bin/env python3
"""
Calibrated quantization & Hyper-Connection rescue builder for Qwen4-35B-A3B MLX checkpoints.

Runs strictly on CPU (`mx.set_default_device(mx.cpu)`) so it never contends with live GPU inference
or benchmark runs.

Modes:
  - q4_g64 (default): Re-quantizes ONLY the 256x40 routed MoE experts (`*.layers.*.mlp.switch_mlp.*`,
    32.21B params) from g32 (5.0 bpw) -> optimal OLS/min-MSE Q4_g64 (4.5 bpw), saving ~1.88 GiB,
    while keeping shared experts, GDN, QSA at Q4_g32, lm_head/embed at Q8_g32, and HC mixers in BF16.
  - hc_rescue: Keeps all non-HC weights from `--src` bit-for-bit while replacing quantized HC mixers
    (e.g. naive `mlx-community/Qwen4-35B-A3B-4bit`, PPL 11.945) with calibrated BF16 HC mixers from
    `--hc-from` (e.g. `models/donedynamics-qwen4-mlx-4bit`).

Examples:
  # Build calibrated Q4_g64 checkpoint from donedynamics-qwen4-mlx-4bit:
  python3 scripts/quant_qwen4.py \\
      --src models/donedynamics-qwen4-mlx-4bit \\
      --dst models/donedynamics-qwen4-mlx-4bit-g64-cal \\
      --mode q4_g64

  # Rescue naive mlx-community/Qwen4-35B-A3B-4bit with BF16 HC mixers from donedynamics:
  python3 scripts/quant_qwen4.py \\
      --src models/mlx-community-qwen4-4bit \\
      --dst models/mlx-community-qwen4-4bit-hc-rescued \\
      --mode hc_rescue \\
      --hc-from models/donedynamics-qwen4-mlx-4bit
"""

import argparse
import json
import os
import re
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import mlx.core as mx

# Strict CPU-only execution: zero Metal/GPU contention with live server or bench-gate.
mx.set_default_device(mx.cpu)

ROUTED_MOE_RE = re.compile(
    r"^(?:language_model\.)?model\.layers\.\d+\.mlp\.switch_mlp\.(gate_proj|up_proj|down_proj)$"
)
DENSE_Q4_RE = re.compile(
    r"^(?:language_model\.)?model\.layers\.\d+\."
    r"(?:linear_attn\.(?:in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)"
    r"|self_attn\.(?:q_proj|k_proj|v_proj|o_proj|indexer\.index_qk_proj)"
    r"|mlp\.shared_expert\.(?:gate_proj|up_proj|down_proj)"
    r"|mlp\.shared_expert_gate)$"
)
HC_KEY_RE = re.compile(
    r"(?:attn_hyper_connection|mlp_hyper_connection|hyper_connection_mixer)"
)


def detect_prefix(keys) -> str:
    for k in keys:
        if k.startswith("language_model.model."):
            return "language_model."
    return ""


def strip_lm_prefix(key: str) -> str:
    return key[len("language_model.") :] if key.startswith("language_model.") else key


def quantize_q4_g64_ols_chunk(w_f32: mx.array, iters: int = 3):
    """Optimal OLS/min-MSE 4-bit affine quantization at group_size=64 on CPU."""
    E, O, I = w_f32.shape
    assert I % 64 == 0, f"in_dim {I} not divisible by 64"
    G = I // 64
    x = w_f32.reshape(E, O, G, 64)

    mn = mx.min(x, axis=-1, keepdims=True)
    mx_v = mx.max(x, axis=-1, keepdims=True)
    sc = mx.maximum((mx_v - mn) * (1.0 / 15.0), 1e-12)
    bi = mn

    sum_x = mx.sum(x, axis=-1, keepdims=True)
    for _ in range(iters):
        q = mx.clip(mx.round((x - bi) / sc), 0.0, 15.0)
        sum_q = mx.sum(q, axis=-1, keepdims=True)
        sum_q2 = mx.sum(q * q, axis=-1, keepdims=True)
        sum_qx = mx.sum(q * x, axis=-1, keepdims=True)
        det = 64.0 * sum_q2 - sum_q * sum_q
        valid = det > 1e-9
        sc_new = mx.where(valid, (64.0 * sum_qx - sum_q * sum_x) / mx.where(valid, det, 1.0), sc)
        bi_new = mx.where(valid, (sum_x - sc_new * sum_q) * (1.0 / 64.0), bi)
        sc = mx.maximum(sc_new, 0.0).astype(mx.bfloat16).astype(mx.float32)
        bi = bi_new.astype(mx.bfloat16).astype(mx.float32)

    inv_sc = mx.where(sc > 0.0, 1.0 / mx.where(sc > 0.0, sc, 1.0), 0.0)
    q_u32 = mx.clip(mx.round((x - bi) * inv_sc), 0.0, 15.0).astype(mx.uint32)

    # Pack 8 4-bit nibbles per uint32 (standard MLX affine Q4 layout)
    q8 = q_u32.reshape(E, O, I // 8, 8)
    packed = (
        q8[..., 0]
        | (q8[..., 1] << 4)
        | (q8[..., 2] << 8)
        | (q8[..., 3] << 12)
        | (q8[..., 4] << 16)
        | (q8[..., 5] << 20)
        | (q8[..., 6] << 24)
        | (q8[..., 7] << 28)
    ).astype(mx.uint32)

    sc_bf16 = sc.squeeze(-1).astype(mx.bfloat16)
    bi_bf16 = bi.squeeze(-1).astype(mx.bfloat16)
    return packed, sc_bf16, bi_bf16


def requant_routed_moe_g64(w: mx.array, s: mx.array, b: mx.array, src_gs: int, chunk_e: int = 32):
    """Dequantize source routed MoE [E, O, I/8] (g32/g64) and OLS-requantize to Q4_g64 in bounded-RAM chunks."""
    E = w.shape[0]
    w_chunks, s_chunks, b_chunks = [], [], []
    err_sq_sum = 0.0
    ref_sq_sum = 0.0
    for e0 in range(0, E, chunk_e):
        e1 = min(E, e0 + chunk_e)
        wf = mx.dequantize(
            w[e0:e1], s[e0:e1], b[e0:e1], group_size=src_gs, bits=4, mode="affine"
        ).astype(mx.float32)
        pw, ps, pb = quantize_q4_g64_ols_chunk(wf, iters=3)
        mx.eval(pw, ps, pb)
        # Verify SNR on the first chunk of each matrix
        if e0 == 0:
            rec = mx.dequantize(pw, ps, pb, group_size=64, bits=4, mode="affine").astype(mx.float32)
            diff = rec - wf
            err_sq_sum += float(mx.sum(diff * diff).item())
            ref_sq_sum += float(mx.sum(wf * wf).item())
        w_chunks.append(pw)
        s_chunks.append(ps)
        b_chunks.append(pb)
    out_w = mx.concatenate(w_chunks, axis=0)
    out_s = mx.concatenate(s_chunks, axis=0)
    out_b = mx.concatenate(b_chunks, axis=0)
    mx.eval(out_w, out_s, out_b)
    import math
    snr_db = 10.0 * math.log10(max(ref_sq_sum, 1e-30) / max(err_sq_sum, 1e-30))
    return out_w, out_s, out_b, snr_db


def requant_2d_q4_g64(w: mx.array, s: mx.array, b: mx.array, src_gs: int):
    """Dequantize a 2D Q4 weight [O, I/8] and OLS-requantize to Q4_g64."""
    wf = mx.dequantize(w, s, b, group_size=src_gs, bits=4, mode="affine").astype(mx.float32)
    pw3, ps3, pb3 = quantize_q4_g64_ols_chunk(wf[None, :, :], iters=3)
    pw, ps, pb = pw3[0], ps3[0], pb3[0]
    mx.eval(pw, ps, pb)
    rec = mx.dequantize(pw, ps, pb, group_size=64, bits=4, mode="affine").astype(mx.float32)
    diff = rec - wf
    err_sq = float(mx.sum(diff * diff).item())
    ref_sq = float(mx.sum(wf * wf).item())
    import math
    snr_db = 10.0 * math.log10(max(ref_sq, 1e-30) / max(err_sq, 1e-30))
    return pw, ps, pb, snr_db


def load_hc_rescue_tensors(hc_dir: Path, target_prefix: str) -> dict:
    """Load all BF16 Hyper-Connection tensors from hc_dir, remapped to target_prefix."""
    idx_path = hc_dir / "model.safetensors.index.json"
    shard_to_keys = defaultdict(list)
    if idx_path.exists():
        wm = json.loads(idx_path.read_text())["weight_map"]
        for k, shard in wm.items():
            if HC_KEY_RE.search(k):
                shard_to_keys[shard].append(k)
    else:
        for sf in sorted(hc_dir.glob("*.safetensors")):
            shard_to_keys[sf.name] = None

    hc_tensors = {}
    for shard, keys in sorted(shard_to_keys.items()):
        data = mx.load(str(hc_dir / shard))
        for k, arr in data.items():
            if not HC_KEY_RE.search(k):
                continue
            if k.endswith(".scales") or k.endswith(".biases"):
                raise ValueError(
                    f"--hc-from {hc_dir} contains quantized HC tensor {k}; expected unquantized BF16 HC mixers"
                )
            base_k = strip_lm_prefix(k)
            dst_k = target_prefix + base_k
            hc_tensors[dst_k] = arr
    if not hc_tensors:
        raise ValueError(f"--hc-from {hc_dir} contained no Hyper-Connection tensors")
    return hc_tensors


def tensor_nbytes(arr: mx.array) -> int:
    return int(arr.size) * int(arr.dtype.size)


def copy_metadata_files(src: Path, dst: Path):
    for p in sorted(src.iterdir()):
        if not p.is_file():
            continue
        if p.name.endswith(".safetensors") or p.name in ("model.safetensors.index.json", "config.json"):
            continue
        if p.name.startswith("."):
            continue
        out_p = dst / p.name
        if out_p.exists():
            out_p.unlink()
        shutil.copy2(p, out_p)
        try:
            os.chmod(out_p, 0o644)
        except OSError:
            pass


def update_config(src_cfg: dict, requant_prefixes: set, rescued_hc: bool) -> dict:
    cfg = json.loads(json.dumps(src_cfg))
    qmap = cfg.get("quantization")
    if isinstance(qmap, dict):
        for p in sorted(requant_prefixes):
            # MLX config.json keys omit the "language_model." prefix
            cfg_key = strip_lm_prefix(p)
            qmap[cfg_key] = {"group_size": 64, "bits": 4, "mode": "affine"}
            if p in qmap:
                qmap[p] = {"group_size": 64, "bits": 4, "mode": "affine"}
        if rescued_hc:
            for k in list(qmap.keys()):
                if HC_KEY_RE.search(k):
                    del qmap[k]
    if "quantization_config" in cfg and isinstance(cfg["quantization_config"], dict):
        qc = cfg["quantization_config"]
        for p in sorted(requant_prefixes):
            cfg_key = strip_lm_prefix(p)
            if cfg_key in qc:
                qc[cfg_key] = {"group_size": 64, "bits": 4, "mode": "affine"}
        if rescued_hc:
            for k in list(qc.keys()):
                if HC_KEY_RE.search(k):
                    del qc[k]
    return cfg


def main():
    ap = argparse.ArgumentParser(
        description="Calibrated Qwen4-35B-A3B Q4_g64 MoE converter & BF16 HC mixer rescue (CPU-only)."
    )
    ap.add_argument("--src", required=True, type=Path, help="Source MLX checkpoint directory")
    ap.add_argument("--dst", required=True, type=Path, help="Destination checkpoint directory (must differ from --src)")
    ap.add_argument("--mode", choices=["q4_g64", "q4_g64_full", "hc_rescue"], default="q4_g64",
                    help="Conversion mode: q4_g64 (routed MoE OLS Q4_g64), q4_g64_full (routed MoE + GDN/QSA/shared OLS Q4_g64, keeping BF16 HC & Q8 lm_head/embed), or hc_rescue")
    ap.add_argument("--hc-from", type=Path, default=None,
                    help="Optional calibrated checkpoint dir providing BF16 Hyper-Connection mixers")
    ap.add_argument("--chunk-experts", type=int, default=32,
                    help="Number of experts processed per CPU chunk (default: 32)")
    ap.add_argument("--overwrite", action="store_true", help="Allow writing into an existing --dst directory")
    args = ap.parse_args()

    src = args.src.resolve()
    dst = args.dst.resolve()
    if not src.is_dir():
        sys.exit(f"ERROR: --src does not exist: {src}")
    if src == dst:
        sys.exit("ERROR: Refusing to overwrite --src in place; pass a distinct --dst directory.")
    if dst.exists() and not args.overwrite:
        sys.exit(f"ERROR: --dst already exists: {dst} (pass --overwrite to replace)")
    if args.mode == "hc_rescue" and args.hc_from is None:
        sys.exit("ERROR: --mode hc_rescue requires --hc-from <calibrated_dir>")

    t0 = time.monotonic()
    idx_path = src / "model.safetensors.index.json"
    if not idx_path.exists():
        sys.exit(f"ERROR: Expected sharded checkpoint with {idx_path}")
    src_index = json.loads(idx_path.read_text())
    src_wm = src_index["weight_map"]
    src_cfg = json.loads((src / "config.json").read_text())

    target_prefix = detect_prefix(src_wm.keys())
    shards = sorted(set(src_wm.values()))
    print(f"[quant_qwen4] mode={args.mode} device={mx.default_device()} shards={len(shards)} prefix='{target_prefix}'")
    print(f"[quant_qwen4] src={src}")
    print(f"[quant_qwen4] dst={dst}")

    hc_rescue = None
    if args.hc_from is not None:
        print(f"[quant_qwen4] loading BF16 HC rescue tensors from {args.hc_from.resolve()}...")
        hc_rescue = load_hc_rescue_tensors(args.hc_from.resolve(), target_prefix)
        print(f"[quant_qwen4] loaded {len(hc_rescue)} BF16 HC rescue tensors")

    dst.mkdir(parents=True, exist_ok=True)
    copy_metadata_files(src, dst)

    new_wm = {}
    total_src_bytes = 0
    total_dst_bytes = 0
    requant_prefixes = set()
    snr_samples = []
    hc_written = set()

    for si, shard_name in enumerate(shards, 1):
        st0 = time.monotonic()
        shard_path = src / shard_name
        src_tensors = mx.load(str(shard_path))
        for arr in src_tensors.values():
            total_src_bytes += tensor_nbytes(arr)

        out_tensors = {}
        handled = set()

        # 1. Identify routed MoE (and dense GDN/QSA/shared for q4_g64_full) triplets in this shard
        if args.mode in ("q4_g64", "q4_g64_full"):
            prefixes_in_shard = sorted({
                k.rsplit(".", 1)[0] for k in src_tensors
                if ROUTED_MOE_RE.match(k.rsplit(".", 1)[0])
                or (args.mode == "q4_g64_full" and DENSE_Q4_RE.match(k.rsplit(".", 1)[0]))
            })
            for pref in prefixes_in_shard:
                wk, sk, bk = pref + ".weight", pref + ".scales", pref + ".biases"
                if wk not in src_tensors or sk not in src_tensors or bk not in src_tensors:
                    raise RuntimeError(f"Split Q4 triplet across shards for {pref}")
                w, s, b = src_tensors[wk], src_tensors[sk], src_tensors[bk]
                in_dim = int(w.shape[-1]) * 8
                src_gs = in_dim // int(s.shape[-1])
                if src_gs == 64:
                    out_tensors[wk], out_tensors[sk], out_tensors[bk] = w, s, b
                elif w.ndim == 3:
                    pw, ps, pb, snr = requant_routed_moe_g64(w, s, b, src_gs=src_gs, chunk_e=args.chunk_experts)
                    out_tensors[wk], out_tensors[sk], out_tensors[bk] = pw, ps, pb
                    snr_samples.append(snr)
                else:
                    pw, ps, pb, snr = requant_2d_q4_g64(w, s, b, src_gs=src_gs)
                    out_tensors[wk], out_tensors[sk], out_tensors[bk] = pw, ps, pb
                    snr_samples.append(snr)
                requant_prefixes.add(pref)
                handled.update((wk, sk, bk))

        # 2. Copy remaining tensors (and apply HC rescue if requested)
        for k, arr in src_tensors.items():
            if k in handled:
                continue
            if hc_rescue is not None and HC_KEY_RE.search(k):
                if k.endswith(".scales") or k.endswith(".biases"):
                    continue  # drop quantized HC scale/bias
                if k in hc_rescue:
                    out_tensors[k] = hc_rescue[k]
                    hc_written.add(k)
                    continue
            out_tensors[k] = arr

        # On the last shard, append any rescued HC keys (e.g. block_inject_weight.weight) not present in src
        if hc_rescue is not None and si == len(shards):
            for k, arr in hc_rescue.items():
                if k not in hc_written:
                    out_tensors[k] = arr
                    hc_written.add(k)

        for k, arr in out_tensors.items():
            new_wm[k] = shard_name
            total_dst_bytes += tensor_nbytes(arr)

        tmp_path = dst / (".tmp_" + shard_name)
        final_path = dst / shard_name
        mx.save_safetensors(str(tmp_path), out_tensors)
        os.replace(tmp_path, final_path)
        dt = time.monotonic() - st0
        print(f"  [{si}/{len(shards)}] {shard_name}: {len(out_tensors)} tensors written in {dt:.1f}s")

    # Write updated index and config atomically
    new_index = {
        "metadata": {"total_size": total_dst_bytes},
        "weight_map": new_wm,
    }
    idx_tmp = dst / "model.safetensors.index.json.tmp"
    idx_tmp.write_text(json.dumps(new_index, indent=2, sort_keys=True) + "\n")
    os.replace(idx_tmp, dst / "model.safetensors.index.json")

    new_cfg = update_config(src_cfg, requant_prefixes, rescued_hc=(hc_rescue is not None))
    cfg_tmp = dst / "config.json.tmp"
    cfg_tmp.write_text(json.dumps(new_cfg, indent=4) + "\n")
    os.replace(cfg_tmp, dst / "config.json")

    saved_gib = (total_src_bytes - total_dst_bytes) / (1024.0 ** 3)
    avg_snr = sum(snr_samples) / max(len(snr_samples), 1) if snr_samples else 0.0
    print(
        f"[quant_qwen4] DONE in {time.monotonic() - t0:.1f}s: "
        f"{total_src_bytes / (1024.0 ** 3):.3f} GiB -> {total_dst_bytes / (1024.0 ** 3):.3f} GiB "
        f"(saved {saved_gib:.3f} GiB), requant_matrices={len(requant_prefixes)}, "
        f"avg_OLS_SNR={avg_snr:.2f} dB, hc_rescued={len(hc_written)}"
    )


if __name__ == "__main__":
    main()
