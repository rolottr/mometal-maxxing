#!/usr/bin/env python3
"""Zero-dependency Supervisor & Control Plane for Qwen4-35B-A3B Execution Cockpit.

Serves scripts/chat_ui.html on :8787 and manages/proxies the mometal inference
engine on :8089 via:
  - GET  /api/engine/status
  - GET  /api/engine/catalog
  - POST /api/engine/apply
"""
from __future__ import annotations

import argparse
from collections import deque
import http.server
import json
import os
import pathlib
import re
import signal
import subprocess
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Set, Tuple
import urllib.error
import urllib.parse
import urllib.request

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
HTML_PATH = SCRIPTS_DIR / "chat_ui.html"
ENGINE_DIR = REPO_ROOT / "vendor" / "mometal"
if not ENGINE_DIR.is_dir() and (REPO_ROOT.parent / "src" / "models").is_dir():
    ENGINE_DIR = REPO_ROOT.parent
DEFAULT_MOMETAL_BIN = ENGINE_DIR / "build" / "mometal"
MODELS_DIR = REPO_ROOT / "models"
HF_HUB_DIR = pathlib.Path.home() / ".cache" / "huggingface" / "hub"

ALLOWED_ROOTS = [
    MODELS_DIR.resolve(),
    HF_HUB_DIR.resolve(),
]

ROOFLINE_GIB_S = 468.7
MAX_POST_BYTES = 65536

# While this file exists (e.g. touched by @bench-gate around GPU runs), the supervisor
# refuses to start or restart the engine. Override with QWEN4_GPU_LOCK.
GPU_LOCK_PATH = pathlib.Path(
    os.environ.get("QWEN4_GPU_LOCK", str(REPO_ROOT / "bench" / ".gpu_busy"))
)
ENGINE_LOG_PATH = pathlib.Path(
    os.environ.get("QWEN4_ENGINE_LOG", str(REPO_ROOT / "bench" / "mometal_serve.log"))
)


def _is_ane_pack_dir(path: pathlib.Path) -> bool:
    """Identify ANE pack directories (e.g. donedynamics-ane-f16) without false-matching names like 'crane'."""
    name_l = path.name.lower()
    if re.search(r"(^|[-_])ane([-_]|$)", name_l):
        return True
    try:
        for entry in os.scandir(path):
            if entry.name.endswith(".mlmodelc"):
                return True
    except OSError:
        pass
    return False


def _strict_int(val: Any) -> Optional[int]:
    """Accept only an actual JSON integer (reject bool, float, str)."""
    if type(val) is int:
        return val
    return None


def gpu_lock_info() -> Optional[str]:
    """Return a short description of the GPU benchmark lock holder, or None if unlocked."""
    try:
        if not GPU_LOCK_PATH.exists():
            return None
        text = GPU_LOCK_PATH.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None
    return (text.splitlines()[0][:120] if text else "bench/.gpu_busy")

VALID_MOE_PRECISION = ("Q4_g32", "Q4_g64", "Q3_MoE", "Q2.5_MoE")
VALID_MOE_BITS = ("auto", "4", "4g64", "3", "2.5")
VALID_HC_BITS = (16, 8, 6, 4)
VALID_HEAD_BITS = (8, 6, 4)
VALID_DFLASH_BITS = ("auto", "8", "4")
VALID_KV_BITS = (16, 8, 4)
VALID_SPEC_MODES = ("auto", "tree24", "tree16", "chain8", "copy32", "mtp", "m1")
VALID_DRAFTERS = ("incoai", "radixark", "mtp", "off")
VALID_METAL_RUNNERS = ("mtl4", "mtl3")
VALID_MOE_BATCHED = ("grouped", "per-slot")
VALID_ANE_ROWS = (256, 384, 512)
VALID_LOOP_DEPTHS = (0, 1, 3)

RUNTIME_MUTABLE_KEYS = frozenset({
    "spec_mode",
    "max_verify_tokens",
    "df_chain_blocks",
    "dyn_horizon",
    "metal_runner",
    "moe_batched",
    "ane_prefill_enabled",
    "max_batch",
})

LOAD_TIME_KEYS = frozenset({
    "model_path",
    "model_name",
    "moe_precision",
    "moe_bits",
    "hc_bits",
    "head_bits",
    "dflash_bits",
    "kv_bits",
    "ple_resident",
    "loop_depth",
    "drafter",
    "drafter_path",
    "ane_models",
    "ane_rows",
})


def _is_within(path: pathlib.Path, root: pathlib.Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def validate_allowed_dir(raw: str) -> Optional[pathlib.Path]:
    """Resolve and verify a directory sits strictly inside approved model roots."""
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s or s.startswith("-") or "\x00" in s:
        return None
    try:
        p = pathlib.Path(s).expanduser().resolve()
    except OSError:
        return None
    if not p.is_dir():
        return None
    for root in ALLOWED_ROOTS:
        if _is_within(p, root):
            return p
    return None


def _dir_safetensors_bytes(path: pathlib.Path) -> int:
    total = 0
    try:
        for entry in os.scandir(path):
            if entry.is_file(follow_symlinks=True) and (
                entry.name.endswith(".safetensors")
                or entry.name.endswith(".bin")
                or entry.name.endswith(".gguf")
            ):
                try:
                    total += entry.stat(follow_symlinks=True).st_size
                except OSError:
                    pass
    except OSError:
        pass
    return total


def _read_json_file(path: pathlib.Path) -> Optional[Dict[str, Any]]:
    try:
        if path.is_file():
            with path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict):
                return data
    except (OSError, json.JSONDecodeError):
        pass
    return None


def _estimate_bpw(moe_precision: str, hc_bits: int) -> float:
    base = {
        "Q4_g32": 5.00,
        "Q4_g64": 4.50,
        "Q3_MoE": 3.50,
        "Q2.5_MoE": 2.75,
    }.get(moe_precision, 5.00)
    hc_adj = {16: 0.14, 8: 0.0, 6: -0.05, 4: -0.09}.get(hc_bits, 0.0)
    return round(max(2.2, base + hc_adj), 2)


def _estimate_active_gb_per_tok(moe_precision: str, hc_bits: int) -> float:
    """Measured M=1 active DRAM GiB/tok on M4 Max (from roofline_baseline.md).

    Q4_g32 + Q8_HC baseline: MoE 0.67 + HC 0.40 + GDN 0.71 + head 0.54 + QSA/PLE 0.17 = 2.49 GiB/tok.
    """
    moe_gib = {
        "Q4_g32": 0.67,
        "Q4_g64": 0.60,
        "Q3_MoE": 0.47,
        "Q2.5_MoE": 0.37,
    }.get(moe_precision, 0.67)
    hc_gib = {16: 0.80, 8: 0.40, 6: 0.32, 4: 0.24}.get(hc_bits, 0.40)
    dense_other_gib = 1.42
    return round(moe_gib + hc_gib + dense_other_gib, 3)


def _infer_moe_precision_from_dir(path: pathlib.Path, cfg: Optional[Dict[str, Any]]) -> str:
    name_l = path.name.lower()
    if "q2.5" in name_l or "q2_5" in name_l or "q25" in name_l:
        return "Q2.5_MoE"
    if "q3" in name_l:
        return "Q3_MoE"
    if "g64" in name_l:
        return "Q4_g64"
    if cfg and isinstance(cfg.get("quantization"), dict):
        q = cfg["quantization"]
        bits = q.get("bits")
        gs = q.get("group_size")
        if bits == 3:
            return "Q3_MoE"
        if bits == 2:
            return "Q2.5_MoE"
        if bits == 4 and gs == 64:
            return "Q4_g64"
        if bits == 4 and gs == 32:
            return "Q4_g32"
    return "Q4_g32"


def _moe_precision_to_bits(moe_precision: str) -> str:
    return {
        "Q4_g32": "4",
        "Q4_g64": "4g64",
        "Q3_MoE": "3",
        "Q2.5_MoE": "2.5",
    }.get(moe_precision, "auto")


def _latest_snapshot(repo_dir: pathlib.Path) -> Optional[pathlib.Path]:
    snaps = repo_dir / "snapshots"
    if not snaps.is_dir():
        return None
    candidates = [p for p in snaps.iterdir() if p.is_dir()]
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def discover_catalog(supported_flags: Optional[Set[str]] = None) -> Dict[str, Any]:
    """Auto-discover local & HF-cached checkpoints, drafters, ANE packs, and presets."""
    sflags = supported_flags or set()
    checkpoints: List[Dict[str, Any]] = []
    seen_paths: Set[str] = set()

    def _add_checkpoint(
        path: pathlib.Path,
        source: str,
        repo_hint: Optional[str] = None,
    ) -> None:
        resolved = str(path.resolve())
        if resolved in seen_paths:
            return
        cfg = _read_json_file(path / "config.json")
        if not cfg:
            return
        low_name = (repo_hint or path.name).lower()
        model_type = str(cfg.get("model_type", "")).lower()
        arch_str = " ".join(str(x) for x in cfg.get("architectures", [])).lower()
        if "dflash" in low_name or "dflash" in model_type or "draft" in low_name:
            return
        if "qwen4" not in low_name and "qwen4" not in model_type and "qwen4" not in arch_str:
            return
        size_bytes = _dir_safetensors_bytes(path)
        if size_bytes == 0:
            return

        seen_paths.add(resolved)
        moe_prec = _infer_moe_precision_from_dir(path, cfg)
        q = cfg.get("quantization") if isinstance(cfg.get("quantization"), dict) else {}
        bits = q.get("bits", 4)
        gs = q.get("group_size", 32)
        display_name = repo_hint or path.name
        tag = moe_prec
        ppl_est = 8.926
        quality_note = "Lossless HC (BF16/Q8_HC)"
        if "g64-full" in low_name or "g64_full" in low_name:
            display_name = "donedynamics Q4_g64_full"
            tag = "Q4_g64"
            ppl_est = 1.167
            quality_note = "Full g64 dense+MoE (169 M=1 · 843 Copy-32)"
        elif "g64-cal" in low_name or "g64_cal" in low_name:
            display_name = "donedynamics Q4_g64_cal"
            tag = "Q4_g64"
            ppl_est = 1.210
            quality_note = "Calibrated OLS g64 MoE + Q4_g32 dense"
        elif "donedynamics" in low_name:
            display_name = (
                "donedynamics Q4_g32"
                if source == "local"
                else "donedynamics Q4_g32 (HF cache)"
            )
            tag = "Q4_g32"
            ppl_est = 1.201
            quality_note = "Verified lossless (848.7 Copy-32 · KL 6.0e-4)"
        elif "mlx-community" in low_name:
            display_name = "mlx-community Q4_g64"
            tag = "Q4_g64"
            ppl_est = 11.945
            quality_note = "Uniform g64 (use calibrated HC)"
        elif "q3" in low_name:
            tag = "Q3_MoE"
            ppl_est = 9.10
            quality_note = "Mixed Q3 routed MoE + Q6/Q8 HC"
        elif "q2.5" in low_name or "q2_5" in low_name:
            tag = "Q2.5_MoE"
            ppl_est = 9.45
            quality_note = "Extreme Q2.5 routed MoE"

        checkpoints.append({
            "id": path.name if source == "local" else f"hf:{repo_hint or path.name}",
            "name": display_name,
            "model_name": repo_hint or f"local/{path.name}",
            "path": resolved,
            "source": source,
            "bits": bits,
            "group_size": gs,
            "moe_precision": tag,
            "bpw": _estimate_bpw(tag, 8),
            "size_gib": round(size_bytes / (1024 ** 3), 2),
            "ppl_est": ppl_est,
            "note": quality_note,
            "available": True,
        })

    if MODELS_DIR.is_dir():
        for child in sorted(MODELS_DIR.iterdir(), key=lambda p: p.name.lower()):
            if child.is_dir() and not _is_ane_pack_dir(child):
                _add_checkpoint(child, "local")

    if HF_HUB_DIR.is_dir():
        for child in sorted(HF_HUB_DIR.iterdir(), key=lambda p: p.name.lower()):
            if not child.is_dir() or not child.name.startswith("models--"):
                continue
            repo_id = child.name[len("models--"):].replace("--", "/", 1)
            low = repo_id.lower()
            if "qwen4" not in low or "dflash" in low or "gguf" in low:
                continue
            snap = _latest_snapshot(child)
            if snap:
                _add_checkpoint(snap, "hf_cache", repo_hint=repo_id)

    # Drafters discovery
    drafters: List[Dict[str, Any]] = []
    incoai_snap: Optional[pathlib.Path] = None
    radixark_snap: Optional[pathlib.Path] = None
    if HF_HUB_DIR.is_dir():
        for child in sorted(HF_HUB_DIR.iterdir(), key=lambda p: p.name.lower()):
            if not child.is_dir() or not child.name.startswith("models--"):
                continue
            low = child.name.lower()
            if "dflash" not in low:
                continue
            snap = _latest_snapshot(child)
            if not snap:
                continue
            if "incoai" in low:
                incoai_snap = snap.resolve()
                drafters.append({
                    "id": "incoai",
                    "name": "incoai DFlash2",
                    "repo": "incoai/Qwen4-35B-A3B-DFlash2",
                    "path": str(incoai_snap),
                    "available": True,
                    "note": "Primary Qwen4 DFlash 2 drafter",
                })
            elif "radixark" in low:
                radixark_snap = snap.resolve()
                drafters.append({
                    "id": "radixark",
                    "name": "RadixArk Dflash2",
                    "repo": "RadixArk/Qwen4-35B-A3B-Dflash2",
                    "path": str(radixark_snap),
                    "available": True,
                    "note": "Alternate DFlash 2 drafter",
                })

    if not incoai_snap:
        drafters.append({
            "id": "incoai",
            "name": "incoai DFlash2 (auto)",
            "repo": "incoai/Qwen4-35B-A3B-DFlash2",
            "path": "auto",
            "available": False,
            "note": "Not cached locally",
        })
    if not radixark_snap:
        drafters.append({
            "id": "radixark",
            "name": "RadixArk Dflash2",
            "repo": "RadixArk/Qwen4-35B-A3B-Dflash2",
            "path": "auto",
            "available": False,
            "note": "Not cached locally",
        })
    drafters.append({
        "id": "mtp",
        "name": "MTP (Built-in)",
        "repo": "built-in",
        "path": "mtp",
        "available": True,
        "note": "Built-in single-token MTP head",
    })
    drafters.append({
        "id": "off",
        "name": "Off (Pure M=1)",
        "repo": "none",
        "path": "off",
        "available": True,
        "note": "No speculative drafter",
    })

    # ANE packs discovery — prefer models/donedynamics-ane-f16-r256 (rebuilt silu=tanh-v2) over fallback
    ane_packs: List[Dict[str, Any]] = []
    default_ane_path: Optional[str] = None
    if MODELS_DIR.is_dir():
        def _ane_sort_key(p: pathlib.Path) -> Tuple[int, str]:
            nl = p.name.lower()
            if nl == "donedynamics-ane-f16-r256":
                return (0, nl)
            if nl.startswith("donedynamics-ane-f16-r"):
                return (1, nl)
            if nl == "donedynamics-ane-f16":
                return (2, nl)
            return (3, nl)

        for child in sorted(MODELS_DIR.iterdir(), key=_ane_sort_key):
            if not child.is_dir() or not _is_ane_pack_dir(child):
                continue
            bundles = sum(1 for x in child.iterdir() if x.name.endswith(".mlmodelc"))
            resolved = str(child.resolve())
            if default_ane_path is None and bundles > 0:
                default_ane_path = resolved
            is_preferred = child.name == "donedynamics-ane-f16-r256"
            ane_packs.append({
                "id": child.name,
                "name": f"3-Slot CoreML ANE ({child.name}{' · default' if is_preferred else ''})",
                "path": resolved,
                "bundles": bundles,
                "available": bundles > 0,
                "preferred": is_preferred,
            })
    ane_packs.append({
        "id": "auto",
        "name": "ANE Auto",
        "path": "auto",
        "bundles": 0,
        "available": True,
    })
    ane_packs.append({
        "id": "off",
        "name": "GPU Only (ANE Off)",
        "path": "off",
        "bundles": 0,
        "available": True,
    })

    # Choose best checkpoints for presets
    ref_ckpt = next(
        (c for c in checkpoints if c["source"] == "local" and "donedynamics" in c["name"].lower() and c["moe_precision"] == "Q4_g32"),
        checkpoints[0] if checkpoints else None,
    )
    g64_cal_ckpt = next(
        (c for c in checkpoints if "g64_cal" in c["name"].lower() or "g64-cal" in c["path"].lower()),
        None,
    )
    g64_full_ckpt = next(
        (c for c in checkpoints if "g64_full" in c["name"].lower() or "g64-full" in c["path"].lower()),
        None,
    )
    q3_ckpt = next((c for c in checkpoints if c["moe_precision"] == "Q3_MoE"), None)
    q25_ckpt = next((c for c in checkpoints if c["moe_precision"] == "Q2.5_MoE"), None)

    ref_path = ref_ckpt["path"] if ref_ckpt else str(MODELS_DIR / "donedynamics-qwen4-mlx-4bit")
    # Max Lossless legitimately falls back to the lossless g32 reference when no calibrated g64 exists.
    g64_path = g64_cal_ckpt["path"] if g64_cal_ckpt else ref_path
    g64_full_path = g64_full_ckpt["path"] if g64_full_ckpt else g64_path
    g64_prec = "Q4_g64" if g64_cal_ckpt else "Q4_g32"
    g64_bits = "4g64" if g64_cal_ckpt else "4"
    # Lossy presets require either a dedicated checkpoint OR Wave-1 runtime --moe-bits + --hc-bits support.
    can_runtime_moe_quant = bool(ref_ckpt) and ("--moe-bits" in sflags) and ("--hc-bits" in sflags)
    q3_available = bool(q3_ckpt) or can_runtime_moe_quant
    q25_available = bool(q25_ckpt) or can_runtime_moe_quant
    q3_path = q3_ckpt["path"] if q3_ckpt else (g64_full_path if can_runtime_moe_quant else "")
    q25_path = q25_ckpt["path"] if q25_ckpt else (g64_full_path if can_runtime_moe_quant else "")
    ane_on_path = default_ane_path or "auto"
    incoai_path = str(incoai_snap) if incoai_snap else "auto"
    df4_opt = "4" if "--dflash-bits" in sflags else "auto"
    head4_opt = 4 if "--head-bits" in sflags else 8

    presets: List[Dict[str, Any]] = [
        {
            "id": "max_lossless",
            "icon": "⚡",
            "label": "Max Lossless",
            "short": "Max Lossless",
            "badge": "848.7 Copy-32",
            "expected_ppl": "1.201 / 1.697 (KL 6.0e-4)",
            "expected_tps": "848.7 Copy-32 · 260 Tree-24 · 2,861 ANE",
            "summary": "Lossless Q4_g32 + Q8_HC + Q8_head + df4 + Tree-24 + Copy-32 + 3-Slot ANE r256 (-32.7% 18k TTFT)",
            "config": {
                "model_path": ref_path,
                "moe_precision": "Q4_g32",
                "moe_bits": "4",
                "hc_bits": 8,
                "head_bits": 8,
                "dflash_bits": df4_opt,
                "kv_bits": 8,
                "ple_resident": False,
                "loop_depth": 0,
                "spec_mode": "tree24",
                "drafter": "incoai",
                "drafter_path": incoai_path,
                "df_chain_blocks": 2,
                "dyn_horizon": True,
                "max_verify_tokens": 24,
                "metal_runner": "mtl4",
                "moe_batched": "grouped",
                "ane_models": ane_on_path,
                "ane_prefill_enabled": True,
                "ane_rows": 256,
                "max_batch": 1,
            },
        },
        {
            "id": "ultra_turbo_q3",
            "icon": "🚀",
            "label": "Ultra Turbo Q3",
            "short": "Turbo Q3",
            "badge": "169.3 M=1",
            "expected_ppl": "1.230 / 1.816 (KL 5.3e-2)",
            "expected_tps": "169.3 M=1 (5.56ms) · 270.5 DF2 · 835.1 Copy-32",
            "summary": "g64-full + Q3_MoE + Q4_HC + Q4_head + df4 + Tree-24 + 3-Slot ANE r256",
            "config": {
                "model_path": q3_path,
                "moe_precision": "Q3_MoE",
                "moe_bits": "3",
                "hc_bits": 4,
                "head_bits": head4_opt,
                "dflash_bits": df4_opt,
                "kv_bits": 8,
                "ple_resident": False,
                "loop_depth": 0,
                "spec_mode": "tree24",
                "drafter": "incoai",
                "drafter_path": incoai_path,
                "df_chain_blocks": 2,
                "dyn_horizon": True,
                "max_verify_tokens": 24,
                "metal_runner": "mtl4",
                "moe_batched": "grouped",
                "ane_models": ane_on_path,
                "ane_prefill_enabled": True,
                "ane_rows": 256,
                "max_batch": 1,
            },
        },
        {
            "id": "extreme_q25",
            "icon": "🔥",
            "label": "Extreme Q2.5",
            "short": "Extreme Q2.5",
            "badge": "2.75 bpw",
            "expected_ppl": "1.305 / 1.843 (KL 5.5e-2)",
            "expected_tps": "144+ M=1 · 235+ DF2 · -45% MoE bytes",
            "summary": "g64-full + Q2.5_MoE (-45% MoE bytes) + Q4_HC + Q4_head + df4 + Tree-24 + KV4",
            "config": {
                "model_path": q25_path,
                "moe_precision": "Q2.5_MoE",
                "moe_bits": "2.5",
                "hc_bits": 4,
                "head_bits": head4_opt,
                "dflash_bits": df4_opt,
                "kv_bits": 4,
                "ple_resident": False,
                "loop_depth": 0,
                "spec_mode": "tree24",
                "drafter": "incoai",
                "drafter_path": incoai_path,
                "df_chain_blocks": 2,
                "dyn_horizon": True,
                "max_verify_tokens": 24,
                "metal_runner": "mtl4",
                "moe_batched": "grouped",
                "ane_models": "off",
                "ane_prefill_enabled": False,
                "ane_rows": 256,
                "max_batch": 1,
            },
        },
        {
            "id": "refactor_m32",
            "icon": "✂️",
            "label": "Refactor M=32",
            "short": "Refactor M=32",
            "badge": "843.1 tok/s",
            "expected_ppl": "1.184 / 1.857 (KL 5.0e-2)",
            "expected_tps": "843.1 Copy-32 · 164.9 M=1 · 5.73ms",
            "summary": "g64-full + Q4_HC + Q4_head + df4 + ContextCopy M=32 + 3-Slot ANE r256",
            "config": {
                "model_path": g64_full_path,
                "moe_precision": "Q4_g64" if (g64_full_ckpt or g64_cal_ckpt) else g64_prec,
                "moe_bits": "4g64" if (g64_full_ckpt or g64_cal_ckpt) else g64_bits,
                "hc_bits": 4 if "--hc-bits" in sflags else 8,
                "head_bits": head4_opt,
                "dflash_bits": df4_opt,
                "kv_bits": 8,
                "ple_resident": False,
                "loop_depth": 0,
                "spec_mode": "copy32",
                "drafter": "incoai",
                "drafter_path": incoai_path,
                "df_chain_blocks": 2,
                "dyn_horizon": True,
                "max_verify_tokens": 32,
                "metal_runner": "mtl4",
                "moe_batched": "grouped",
                "ane_models": ane_on_path,
                "ane_prefill_enabled": True,
                "ane_rows": 256,
                "max_batch": 1,
            },
        },
        {
            "id": "reference_quality",
            "icon": "🎯",
            "label": "Reference Quality",
            "short": "Reference",
            "badge": "848.7 / 2,861 ANE",
            "expected_ppl": "1.201 / 1.697 (KL 6.0e-4)",
            "expected_tps": "848.7 Copy-32 · 324 B=4 · 2,861 ANE",
            "summary": "Lossless donedynamics Q4_g32 + Q8_HC + KV8 + Auto M=32 + 3-Slot ANE r256 + B=4 batched spec",
            "config": {
                "model_path": ref_path,
                "moe_precision": "Q4_g32",
                "moe_bits": "4",
                "hc_bits": 8,
                "head_bits": 8,
                "dflash_bits": "auto",
                "kv_bits": 8,
                "ple_resident": False,
                "loop_depth": 0,
                "spec_mode": "auto",
                "drafter": "incoai",
                "drafter_path": incoai_path,
                "df_chain_blocks": 2,
                "dyn_horizon": True,
                "max_verify_tokens": 32,
                "metal_runner": "mtl4",
                "moe_batched": "grouped",
                "ane_models": ane_on_path,
                "ane_prefill_enabled": True,
                "ane_rows": 256,
                "max_batch": 4 if "--max-batch" in sflags else 1,
            },
        },
        {
            "id": "raw_m1",
            "icon": "🔬",
            "label": "Raw M=1 Roofline",
            "short": "Raw M=1",
            "badge": "141.4 tok/s",
            "expected_ppl": "1.201 / 1.697 (KL 6.0e-4)",
            "expected_tps": "141.4 tok/s · 6.70ms · 79.5% roof",
            "summary": "Drafter off, pure M=1 decode for M4 Max 468.7 GiB/s DRAM roofline verification",
            "config": {
                "model_path": ref_path,
                "moe_precision": "Q4_g32",
                "moe_bits": "4",
                "hc_bits": 8,
                "head_bits": 8,
                "dflash_bits": "auto",
                "kv_bits": 8,
                "ple_resident": False,
                "loop_depth": 0,
                "spec_mode": "m1",
                "drafter": "off",
                "drafter_path": "off",
                "df_chain_blocks": 1,
                "dyn_horizon": False,
                "max_verify_tokens": 1,
                "metal_runner": "mtl4",
                "moe_batched": "per-slot",
                "ane_models": "off",
                "ane_prefill_enabled": False,
                "ane_rows": 256,
                "max_batch": 1,
            },
        },
    ]

    unavailable = {
        "ultra_turbo_q3": None if q3_available else "Requires Q3-MoE checkpoint or Wave-1 --moe-bits binary",
        "extreme_q25": None if q25_available else "Requires Q2.5-MoE checkpoint or Wave-1 --moe-bits binary",
    }
    for p in presets:
        reason = unavailable.get(p["id"])
        p["available"] = reason is None
        p["unavailable_reason"] = reason

    return {
        "checkpoints": checkpoints,
        "drafters": drafters,
        "ane_packs": ane_packs,
        "presets": presets,
        "hardware": {
            "device": "Apple M4 Max",
            "ram_gib": 64,
            "roofline_gib_s": ROOFLINE_GIB_S,
        },
        "runtime_mutable_keys": sorted(RUNTIME_MUTABLE_KEYS),
        "load_time_keys": sorted(LOAD_TIME_KEYS),
    }


def _http_json(
    url: str,
    method: str = "GET",
    payload: Optional[Dict[str, Any]] = None,
    timeout: float = 1.5,
) -> Tuple[int, Optional[Dict[str, Any]], str]:
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw) if raw else {}
            except json.JSONDecodeError:
                parsed = None
            return resp.status, parsed if isinstance(parsed, dict) else None, raw
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            parsed = None
        return err.code, parsed if isinstance(parsed, dict) else None, raw
    except Exception as exc:
        return 0, None, str(exc)


class EngineSupervisor:
    """Supervises a local mometal serve process and adopts external instances."""

    def __init__(self, binary_path: pathlib.Path, engine_host: str, engine_port: int) -> None:
        self.binary_path = binary_path
        self.engine_host = engine_host
        self.engine_port = engine_port
        self.api_base = f"http://{engine_host}:{engine_port}"

        self._lock = threading.RLock()
        self._proc: Optional[subprocess.Popen[str]] = None
        self._managed_args: List[str] = []
        self._desired_config: Dict[str, Any] = {}
        self._skipped_flags: List[Dict[str, str]] = []
        self._log_tail: Deque[str] = deque(maxlen=60)

        self._boot: Dict[str, Any] = {
            "active": False,
            "phase": "idle",
            "progress_pct": 100,
            "message": "",
            "started_at": None,
            "elapsed_s": 0.0,
            "last_error": None,
        }
        self._reload_seq = 0

        self._help_cache_sig: Optional[Tuple[str, float, int]] = None
        self._supported_flags: Set[str] = set()

    def probe_supported_flags(self) -> Set[str]:
        with self._lock:
            if not self.binary_path.is_file():
                self._help_cache_sig = None
                self._supported_flags = set()
                return set()
            try:
                st = self.binary_path.stat()
                sig = (str(self.binary_path), st.st_mtime, st.st_size)
            except OSError:
                return set(self._supported_flags)
            if sig == self._help_cache_sig and self._supported_flags:
                return set(self._supported_flags)

        flags: Set[str] = set()
        try:
            res = subprocess.run(
                [str(self.binary_path), "serve", "--help"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=3.0,
                check=False,
            )
            out = res.stdout or ""
            for m in re.finditer(r"(?<![A-Za-z0-9-])(--[a-z][a-z0-9-]*)", out):
                flags.add(m.group(1))
        except Exception:
            pass

        with self._lock:
            self._help_cache_sig = sig
            self._supported_flags = flags
            return set(flags)

    def _find_external_server(self) -> Optional[Tuple[int, List[str], float]]:
        """Return (pid, argv, rss_gib) if a mometal serve process listens on engine_port."""
        try:
            res = subprocess.run(
                ["lsof", "-nP", f"-iTCP:{self.engine_port}", "-sTCP:LISTEN", "-Fp"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=1.5,
                check=False,
            )
        except Exception:
            return None
        pids: List[int] = []
        for line in (res.stdout or "").splitlines():
            if line.startswith("p"):
                try:
                    pids.append(int(line[1:]))
                except ValueError:
                    pass
        for pid in pids:
            try:
                ps_res = subprocess.run(
                    ["ps", "-ww", "-p", str(pid), "-o", "rss=,args="],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    timeout=1.5,
                    check=False,
                )
                line = (ps_res.stdout or "").strip()
                if not line:
                    continue
                parts = line.split(None, 1)
                rss_kb = int(parts[0]) if parts[0].isdigit() else 0
                cmd_str = parts[1] if len(parts) > 1 else ""
                if "mometal" in cmd_str and "serve" in cmd_str:
                    argv = cmd_str.split()
                    return pid, argv, round(rss_kb / (1024.0 * 1024.0), 2)
            except Exception:
                continue
        return None

    def _parse_cli_args(self, argv: List[str]) -> Dict[str, Any]:
        """Parse mometal serve CLI arguments into normalized config dict."""
        cfg: Dict[str, Any] = {
            "model_path": str(MODELS_DIR / "donedynamics-qwen4-mlx-4bit"),
            "model_name": "donedynamics/Qwen4-35B-A3B-MLX-4bit",
            "moe_precision": "Q4_g32",
            "moe_bits": "4",
            "hc_bits": 8,
            "head_bits": 8,
            "dflash_bits": "auto",
            "kv_bits": 8,
            "ple_resident": False,
            "loop_depth": 0,
            "spec_mode": "auto",
            "drafter": "incoai",
            "drafter_path": "auto",
            "df_chain_blocks": 1,
            "dyn_horizon": True,
            "max_verify_tokens": 16,
            "metal_runner": "mtl4",
            "moe_batched": "grouped",
            "ane_models": "off",
            "ane_prefill_enabled": False,
            "ane_loaded": False,
            "ane_enabled": False,
            "ane_rows": 256,
            "max_batch": 1,
        }
        i = 0
        n = len(argv)
        while i < n:
            tok = argv[i]
            nxt = argv[i + 1] if i + 1 < n else None
            if tok in ("--model", "-m") and nxt:
                p = pathlib.Path(nxt).expanduser()
                if not p.is_absolute():
                    p = (REPO_ROOT / p).resolve()
                else:
                    p = p.resolve()
                cfg["model_path"] = str(p)
                cfg["moe_precision"] = _infer_moe_precision_from_dir(p, _read_json_file(p / "config.json"))
                cfg["moe_bits"] = _moe_precision_to_bits(cfg["moe_precision"])
                i += 2
            elif tok == "--model-name" and nxt:
                cfg["model_name"] = nxt
                i += 2
            elif tok == "--dflash" and nxt:
                low = nxt.lower()
                if low in ("off", "auto"):
                    cfg["drafter_path"] = low
                else:
                    dp = pathlib.Path(nxt).expanduser()
                    cfg["drafter_path"] = str((REPO_ROOT / dp).resolve() if not dp.is_absolute() else dp.resolve())
                if low == "off":
                    cfg["drafter"] = "off"
                elif "radixark" in low:
                    cfg["drafter"] = "radixark"
                elif "incoai" in low or low == "auto":
                    cfg["drafter"] = "incoai"
                else:
                    cfg["drafter"] = "incoai"
                i += 2
            elif tok == "--no-dflash":
                cfg["drafter"] = "mtp"
                cfg["drafter_path"] = "off"
                i += 1
            elif tok == "--mtp" and nxt:
                if nxt.lower() == "off" and cfg.get("drafter") == "mtp":
                    cfg["drafter"] = "off"
                i += 2
            elif tok == "--ane-models" and nxt:
                low = nxt.lower()
                if low in ("off", "auto"):
                    cfg["ane_models"] = low
                else:
                    ap = pathlib.Path(nxt).expanduser()
                    cfg["ane_models"] = str((REPO_ROOT / ap).resolve() if not ap.is_absolute() else ap.resolve())
                ane_on = low != "off"
                cfg["ane_loaded"] = ane_on
                cfg["ane_prefill_enabled"] = ane_on
                cfg["ane_enabled"] = ane_on
                i += 2
            elif tok == "--ane-prefill" and nxt:
                cfg["ane_prefill_enabled"] = nxt.lower() in ("on", "true", "1")
                cfg["ane_enabled"] = bool(cfg["ane_loaded"] and cfg["ane_prefill_enabled"])
                i += 2
            elif tok == "--ane-rows" and nxt and nxt.isdigit():
                cfg["ane_rows"] = int(nxt)
                i += 2
            elif tok == "--kv-bits" and nxt and nxt.isdigit():
                cfg["kv_bits"] = int(nxt)
                i += 2
            elif tok == "--ple-resident":
                cfg["ple_resident"] = True
                i += 1
            elif tok == "--loop" and nxt:
                if nxt.lower() != "off":
                    cfg["loop_depth"] = 3
                else:
                    cfg["loop_depth"] = 0
                i += 2
            elif tok == "--no-loop":
                cfg["loop_depth"] = 0
                i += 1
            elif tok == "--loop-depth" and nxt and nxt.isdigit():
                d = int(nxt)
                cfg["loop_depth"] = 0 if d <= 1 else d
                i += 2
            elif tok == "--spec-mode" and nxt:
                cfg["spec_mode"] = nxt
                i += 2
            elif tok == "--max-verify-tokens" and nxt and nxt.isdigit():
                cfg["max_verify_tokens"] = int(nxt)
                i += 2
            elif tok == "--df-chain-blocks" and nxt and nxt.isdigit():
                cfg["df_chain_blocks"] = int(nxt)
                i += 2
            elif tok == "--dyn-horizon":
                cfg["dyn_horizon"] = True
                i += 1
            elif tok == "--no-dyn-horizon":
                cfg["dyn_horizon"] = False
                i += 1
            elif tok == "--moe-bits" and nxt:
                cfg["moe_bits"] = nxt
                if nxt == "4g64":
                    cfg["moe_precision"] = "Q4_g64"
                elif nxt == "3":
                    cfg["moe_precision"] = "Q3_MoE"
                elif nxt == "2.5":
                    cfg["moe_precision"] = "Q2.5_MoE"
                elif nxt == "4":
                    cfg["moe_precision"] = "Q4_g32"
                i += 2
            elif tok == "--hc-bits" and nxt and nxt.isdigit():
                cfg["hc_bits"] = int(nxt)
                i += 2
            elif tok == "--head-bits" and nxt and nxt.isdigit():
                cfg["head_bits"] = int(nxt)
                i += 2
            elif tok == "--dflash-bits" and nxt:
                cfg["dflash_bits"] = nxt
                i += 2
            elif tok == "--moe-batched" and nxt:
                cfg["moe_batched"] = nxt
                i += 2
            elif tok == "--metal-runner" and nxt:
                cfg["metal_runner"] = nxt
                i += 2
            elif tok == "--max-batch" and nxt and nxt.isdigit():
                cfg["max_batch"] = int(nxt)
                i += 2
            else:
                i += 1
        return cfg

    def _merge_engine_info(self, base_cfg: Dict[str, Any], info: Dict[str, Any]) -> Dict[str, Any]:
        """Overlay live GET /v1/engine/info onto parsed CLI config."""
        cfg = dict(base_cfg)
        key_map = [
            "model_path",
            "model_name",
            "hc_bits",
            "head_bits",
            "dflash_bits",
            "kv_bits",
            "ple_resident",
            "spec_mode",
            "max_verify_tokens",
            "df_chain_blocks",
            "dyn_horizon",
            "metal_runner",
            "moe_batched",
            "ane_rows",
            "max_batch",
            "ane_enabled",
            "ane_loaded",
            "ane_prefill_enabled",
        ]
        for k in key_map:
            if k in info and info[k] is not None:
                cfg[k] = info[k]
        # Normalize live drafter ("dflash" -> preserve CLI incoai/radixark choice) and loop_depth (1 -> 0 off)
        if info.get("drafter") is not None:
            dr = str(info["drafter"]).lower()
            if dr == "dflash":
                if cfg.get("drafter") not in ("incoai", "radixark"):
                    cfg["drafter"] = "incoai"
            elif dr in ("none", "", "off"):
                cfg["drafter"] = "off"
            elif dr in VALID_DRAFTERS:
                cfg["drafter"] = dr
        if info.get("loop_depth") is not None:
            try:
                ld = int(info["loop_depth"])
                cfg["loop_depth"] = 0 if ld <= 1 else ld
            except (TypeError, ValueError):
                pass
        if info.get("ane_dir"):
            cfg["ane_models"] = info["ane_dir"]
        elif info.get("ane_loaded") is False and not info.get("ane_enabled"):
            cfg["ane_models"] = "off"
        if info.get("moe_bits") is not None:
            mb = str(info["moe_bits"])
            cfg["moe_bits"] = mb
            if mb in VALID_MOE_PRECISION:
                cfg["moe_precision"] = mb
            elif mb == "4g64":
                cfg["moe_precision"] = "Q4_g64"
            elif mb == "3":
                cfg["moe_precision"] = "Q3_MoE"
            elif mb == "2.5":
                cfg["moe_precision"] = "Q2.5_MoE"
            elif mb == "4":
                cfg["moe_precision"] = "Q4_g32"
        if info.get("checkpoint") and not info.get("model_path"):
            cfg["model_path"] = info["checkpoint"]
        return cfg

    def _extract_telemetry(self, info: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        empty: Dict[str, Any] = {
            "ttft_ms": None,
            "prefill_tok_s": None,
            "decode_tok_s": None,
            "tok_per_round": None,
            "draft_accept_pct": None,
            "verify_ms": None,
            "ane_used": None,
            "prompt_tokens": None,
            "cached_tokens": None,
            "completion_tokens": None,
            "batch_size": None,
            "finished_unix_ms": None,
        }
        if not info:
            return empty
        src = info.get("telemetry") if isinstance(info.get("telemetry"), dict) else info
        out = dict(empty)
        for k in out:
            if k in src and src[k] is not None:
                out[k] = src[k]
            elif k in info and info[k] is not None:
                out[k] = info[k]
        return out

    def _match_active_preset(self, cfg: Dict[str, Any], presets: List[Dict[str, Any]]) -> str:
        compare_keys = (
            "moe_precision",
            "hc_bits",
            "kv_bits",
            "spec_mode",
            "drafter",
            "max_verify_tokens",
            "moe_batched",
            "metal_runner",
        )
        for p in presets:
            pc = p["config"]
            if all(cfg.get(k) == pc.get(k) for k in compare_keys):
                ane_want = pc.get("ane_models", "off") != "off"
                ane_have = bool(cfg.get("ane_enabled") or (cfg.get("ane_models", "off") != "off"))
                if ane_want == ane_have:
                    return p["id"]
        return "custom"

    def get_status(self) -> Dict[str, Any]:
        supported_flags = sorted(self.probe_supported_flags())
        bin_exists = self.binary_path.is_file()
        bin_mtime = self.binary_path.stat().st_mtime if bin_exists else None

        with self._lock:
            managed_alive = self._proc is not None and self._proc.poll() is None
            managed_pid = self._proc.pid if managed_alive and self._proc is not None else None
            managed_args = list(self._managed_args) if managed_alive else []
            boot = dict(self._boot)
            if boot.get("active") and boot.get("started_at"):
                boot["elapsed_s"] = round(time.time() - float(boot["started_at"]), 1)
            boot["log_tail"] = list(self._log_tail)[-25:]
            skipped_flags = list(self._skipped_flags)
            desired_overlay = dict(self._desired_config)

        ext_info = None if managed_alive else self._find_external_server()
        pid = managed_pid if managed_alive else (ext_info[0] if ext_info else None)
        argv = managed_args if managed_alive else (ext_info[1] if ext_info else [])
        rss_gib = ext_info[2] if ext_info else 0.0
        if managed_alive and managed_pid:
            try:
                ps_res = subprocess.run(
                    ["ps", "-p", str(managed_pid), "-o", "rss="],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    timeout=1.0,
                    check=False,
                )
                rss_s = (ps_res.stdout or "").strip()
                if rss_s.isdigit():
                    rss_gib = round(int(rss_s) / (1024.0 * 1024.0), 2)
            except Exception:
                pass

        # Probe live HTTP endpoints on :8089
        engine_info: Optional[Dict[str, Any]] = None
        engine_api_supported = False
        healthy = False
        live_model_id: Optional[str] = None

        code, data, _ = _http_json(f"{self.api_base}/v1/engine/info", timeout=1.2)
        if code == 200 and isinstance(data, dict):
            engine_info = data
            engine_api_supported = True
            healthy = True
            if data.get("model_name"):
                live_model_id = str(data["model_name"])
        else:
            mcode, mdata, _ = _http_json(f"{self.api_base}/v1/models", timeout=1.2)
            if mcode == 200 and isinstance(mdata, dict):
                healthy = True
                arr = mdata.get("data")
                if isinstance(arr, list) and arr and isinstance(arr[0], dict) and arr[0].get("id"):
                    live_model_id = str(arr[0]["id"])

        cfg = self._parse_cli_args(argv) if argv else self._parse_cli_args([])
        if live_model_id and not argv:
            cfg["model_name"] = live_model_id
        if engine_info:
            cfg = self._merge_engine_info(cfg, engine_info)

        if boot.get("active"):
            state = "reloading" if boot.get("phase") != "starting" else "starting"
        elif healthy:
            state = "online"
        elif boot.get("last_error"):
            state = "error"
        else:
            state = "offline"

        bpw = (
            float(engine_info["bpw"])
            if engine_info and isinstance(engine_info.get("bpw"), (int, float))
            else _estimate_bpw(str(cfg["moe_precision"]), int(cfg["hc_bits"]))
        )
        if engine_info and isinstance(engine_info.get("memory_footprint_gib"), (int, float)):
            mem_gib = float(engine_info["memory_footprint_gib"])
            mem_kind = "footprint"
        elif engine_info and isinstance(engine_info.get("phys_footprint_gib"), (int, float)):
            mem_gib = float(engine_info["phys_footprint_gib"])
            mem_kind = "footprint"
        else:
            mem_gib = rss_gib
            mem_kind = "rss"
        active_gb_tok = _estimate_active_gb_per_tok(str(cfg["moe_precision"]), int(cfg["hc_bits"]))
        mutable_keys = (
            list(engine_info["mutable_keys"])
            if engine_info and isinstance(engine_info.get("mutable_keys"), list)
            else ([] if not engine_api_supported else sorted(RUNTIME_MUTABLE_KEYS))
        )
        batch_info = (
            engine_info["batch"]
            if engine_info and isinstance(engine_info.get("batch"), dict)
            else {"active": 0, "queued": 0, "max_batch": int(cfg["max_batch"])}
        )

        catalog = discover_catalog(set(supported_flags))
        active_preset = self._match_active_preset(cfg, catalog["presets"])

        return {
            "state": state,
            "healthy": healthy,
            "managed": managed_alive,
            "pid": pid,
            "port": self.engine_port,
            "api_base": self.api_base,
            "engine_api_supported": engine_api_supported,
            "mutable_keys": mutable_keys,
            "supported_flags": supported_flags,
            "binary": {
                "path": str(self.binary_path),
                "exists": bin_exists,
                "mtime": bin_mtime,
            },
            "active_cli_args": argv,
            "skipped_flags": skipped_flags,
            "gpu_lock": gpu_lock_info(),
            "boot": boot,
            "config": cfg,
            "desired": desired_overlay,
            "batch": batch_info,
            "uptime_s": engine_info.get("uptime_s") if engine_info else None,
            "version": engine_info.get("version") if engine_info else None,
            "active_preset": active_preset,
            "metrics": {
                "bpw": bpw,
                "active_gb_per_tok": active_gb_tok,
                "roofline_gib_s": ROOFLINE_GIB_S,
                "memory_footprint_gib": round(mem_gib, 2),
                "memory_kind": mem_kind,
                "telemetry": self._extract_telemetry(engine_info),
            },
        }

    def validate_and_normalize_patch(
        self,
        patch: Dict[str, Any],
        current_cfg: Dict[str, Any],
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """Validate incoming apply payload strictly against allowlists and ranges."""
        if not isinstance(patch, dict):
            return None, "Request body must be a JSON object."

        allowed_patch_keys = (
            RUNTIME_MUTABLE_KEYS
            | LOAD_TIME_KEYS
            | {"preset", "force_reload", "dry_run"}
        )
        unknown_keys = sorted(k for k in patch.keys() if k not in allowed_patch_keys)
        if unknown_keys:
            return None, f"Unknown configuration key(s): {', '.join(unknown_keys)}"

        catalog = discover_catalog(self.probe_supported_flags())
        merged = dict(current_cfg)

        # Optional preset expansion first (explicit fields in patch override preset)
        if "preset" in patch and patch["preset"] is not None:
            pid = str(patch["preset"])
            preset = next((p for p in catalog["presets"] if p["id"] == pid), None)
            if not preset:
                return None, f"Unknown preset: {pid}"
            if not preset.get("available", True):
                reason = preset.get("unavailable_reason") or "checkpoint or engine support missing"
                return None, f"Preset '{pid}' is unavailable: {reason}"
            merged.update(preset["config"])

        if "model_path" in patch and patch["model_path"] is not None:
            p = validate_allowed_dir(str(patch["model_path"]))
            if not p:
                return None, "Invalid model_path: must be an existing directory under models/ or HF cache."
            merged["model_path"] = str(p)
            ckpt = next((c for c in catalog["checkpoints"] if c["path"] == str(p)), None)
            if ckpt:
                merged["model_name"] = ckpt["model_name"]
                if "moe_precision" not in patch:
                    merged["moe_precision"] = ckpt["moe_precision"]
                    merged["moe_bits"] = _moe_precision_to_bits(ckpt["moe_precision"])

        if "moe_precision" in patch and patch["moe_precision"] is not None:
            mp = str(patch["moe_precision"])
            if mp not in VALID_MOE_PRECISION:
                return None, f"Invalid moe_precision: {mp}"
            merged["moe_precision"] = mp
            merged["moe_bits"] = _moe_precision_to_bits(mp)

        if "moe_bits" in patch and patch["moe_bits"] is not None:
            mb = str(patch["moe_bits"])
            if mb not in VALID_MOE_BITS:
                return None, f"Invalid moe_bits: {mb}"
            merged["moe_bits"] = mb

        if "hc_bits" in patch and patch["hc_bits"] is not None:
            hb = _strict_int(patch["hc_bits"])
            if hb is None:
                return None, "hc_bits must be an integer."
            if hb not in VALID_HC_BITS:
                return None, f"Invalid hc_bits: {hb}"
            merged["hc_bits"] = hb

        if "head_bits" in patch and patch["head_bits"] is not None:
            head_b = _strict_int(patch["head_bits"])
            if head_b is None:
                return None, "head_bits must be an integer."
            if head_b not in VALID_HEAD_BITS:
                return None, f"Invalid head_bits: {head_b}"
            merged["head_bits"] = head_b

        if "dflash_bits" in patch and patch["dflash_bits"] is not None:
            dfb = str(patch["dflash_bits"])
            if dfb not in VALID_DFLASH_BITS:
                return None, f"Invalid dflash_bits: {dfb}"
            merged["dflash_bits"] = dfb

        if "kv_bits" in patch and patch["kv_bits"] is not None:
            kb = _strict_int(patch["kv_bits"])
            if kb is None:
                return None, "kv_bits must be an integer."
            if kb not in VALID_KV_BITS:
                return None, f"Invalid kv_bits: {kb}"
            merged["kv_bits"] = kb

        if "ple_resident" in patch and patch["ple_resident"] is not None:
            if not isinstance(patch["ple_resident"], bool):
                return None, "ple_resident must be a boolean."
            merged["ple_resident"] = patch["ple_resident"]

        if "loop_depth" in patch and patch["loop_depth"] is not None:
            ld = _strict_int(patch["loop_depth"])
            if ld is None:
                return None, "loop_depth must be an integer."
            if ld not in VALID_LOOP_DEPTHS:
                return None, f"Invalid loop_depth: {ld}"
            merged["loop_depth"] = ld

        if "spec_mode" in patch and patch["spec_mode"] is not None:
            sm = str(patch["spec_mode"])
            if sm not in VALID_SPEC_MODES:
                return None, f"Invalid spec_mode: {sm}"
            merged["spec_mode"] = sm

        if "drafter" in patch and patch["drafter"] is not None:
            dr = str(patch["drafter"])
            if dr not in VALID_DRAFTERS:
                return None, f"Invalid drafter: {dr}"
            merged["drafter"] = dr
            d_entry = next((d for d in catalog["drafters"] if d["id"] == dr), None)
            if d_entry:
                merged["drafter_path"] = d_entry["path"]

        if "drafter_path" in patch and patch["drafter_path"] is not None:
            dp = str(patch["drafter_path"]).strip()
            if dp in ("auto", "off", "mtp"):
                merged["drafter_path"] = dp
            else:
                vp = validate_allowed_dir(dp)
                if not vp:
                    return None, "Invalid drafter_path: must be auto, off, mtp, or an approved directory."
                merged["drafter_path"] = str(vp)

        if "df_chain_blocks" in patch and patch["df_chain_blocks"] is not None:
            cb = _strict_int(patch["df_chain_blocks"])
            if cb is None:
                return None, "df_chain_blocks must be an integer (1 or 2)."
            if cb not in (1, 2):
                return None, f"Invalid df_chain_blocks: {cb}"
            merged["df_chain_blocks"] = cb

        if "dyn_horizon" in patch and patch["dyn_horizon"] is not None:
            if not isinstance(patch["dyn_horizon"], bool):
                return None, "dyn_horizon must be a boolean."
            merged["dyn_horizon"] = patch["dyn_horizon"]

        if "max_verify_tokens" in patch and patch["max_verify_tokens"] is not None:
            mvt = _strict_int(patch["max_verify_tokens"])
            if mvt is None:
                return None, "max_verify_tokens must be an integer."
            if not (1 <= mvt <= 32):
                return None, f"max_verify_tokens out of range 1..32: {mvt}"
            merged["max_verify_tokens"] = mvt

        if "metal_runner" in patch and patch["metal_runner"] is not None:
            mr = str(patch["metal_runner"])
            if mr not in VALID_METAL_RUNNERS:
                return None, f"Invalid metal_runner: {mr}"
            merged["metal_runner"] = mr

        if "moe_batched" in patch and patch["moe_batched"] is not None:
            mb = str(patch["moe_batched"])
            if mb not in VALID_MOE_BATCHED:
                return None, f"Invalid moe_batched: {mb}"
            merged["moe_batched"] = mb

        if "ane_models" in patch and patch["ane_models"] is not None:
            am = str(patch["ane_models"]).strip()
            if am in ("off", "auto"):
                merged["ane_models"] = am
            else:
                vp = validate_allowed_dir(am)
                if not vp:
                    return None, "Invalid ane_models: must be off, auto, or an approved directory."
                merged["ane_models"] = str(vp)
            merged["ane_prefill_enabled"] = merged["ane_models"] != "off"

        if "ane_prefill_enabled" in patch and patch["ane_prefill_enabled"] is not None:
            if not isinstance(patch["ane_prefill_enabled"], bool):
                return None, "ane_prefill_enabled must be a boolean."
            merged["ane_prefill_enabled"] = patch["ane_prefill_enabled"]

        if "ane_rows" in patch and patch["ane_rows"] is not None:
            ar = _strict_int(patch["ane_rows"])
            if ar is None:
                return None, "ane_rows must be an integer."
            if ar not in VALID_ANE_ROWS:
                return None, f"Invalid ane_rows: {ar}"
            merged["ane_rows"] = ar

        if "max_batch" in patch and patch["max_batch"] is not None:
            b = _strict_int(patch["max_batch"])
            if b is None:
                return None, "max_batch must be an integer."
            if not (1 <= b <= 4):
                return None, f"max_batch out of range 1..4: {b}"
            merged["max_batch"] = b

        return merged, None

    def build_cli_command(
        self,
        cfg: Dict[str, Any],
        supported_flags: Set[str],
    ) -> Tuple[List[str], List[Dict[str, str]]]:
        """Build safe argv list for mometal serve, skipping flags unsupported by binary."""
        cmd: List[str] = [
            str(self.binary_path),
            "serve",
            "--model",
            str(cfg["model_path"]),
            "--model-name",
            str(cfg.get("model_name") or pathlib.Path(str(cfg["model_path"])).name),
            "--kv-bits",
            str(int(cfg["kv_bits"])),
            "--host",
            self.engine_host,
            "--port",
            str(self.engine_port),
        ]
        skipped: List[Dict[str, str]] = []

        def add_opt(flag: str, value: Optional[str] = None, always: bool = False) -> None:
            if always or flag in supported_flags:
                cmd.append(flag)
                if value is not None:
                    cmd.append(value)
            else:
                skipped.append({
                    "flag": flag,
                    "value": "" if value is None else value,
                    "reason": "unsupported_by_binary",
                })

        # Drafter flags
        drafter = str(cfg.get("drafter", "incoai"))
        drafter_path = str(cfg.get("drafter_path", "auto"))
        if drafter == "off":
            add_opt("--dflash", "off", always=True)
            add_opt("--mtp", "off", always=True)
        elif drafter == "mtp":
            add_opt("--dflash", "off", always=True)
            add_opt("--mtp", "auto", always=True)
        else:
            add_opt("--dflash", drafter_path if drafter_path != "mtp" else "auto", always=True)

        # ANE flags
        ane_models = str(cfg.get("ane_models", "off"))
        add_opt("--ane-models", ane_models, always=True)
        if ane_models != "off":
            add_opt("--ane-rows", str(int(cfg.get("ane_rows", 256))), always=True)
            ane_prefill = "on" if cfg.get("ane_prefill_enabled", True) else "off"
            add_opt("--ane-prefill", ane_prefill)

        # PLE & Recurrent Loop
        if cfg.get("ple_resident"):
            add_opt("--ple-resident")
        loop_depth = int(cfg.get("loop_depth", 0))
        if loop_depth > 1:
            add_opt("--loop", "auto", always=True)
            add_opt("--loop-depth", str(loop_depth), always=True)

        # Wave 1 engine tuning flags (degrade gracefully if binary predates them)
        add_opt("--spec-mode", str(cfg.get("spec_mode", "auto")))
        add_opt("--max-verify-tokens", str(int(cfg.get("max_verify_tokens", 16))))
        add_opt("--df-chain-blocks", str(int(cfg.get("df_chain_blocks", 1))))
        if cfg.get("dyn_horizon", True):
            if "--dyn-horizon" in supported_flags:
                cmd.append("--dyn-horizon")
        else:
            add_opt("--no-dyn-horizon")

        moe_bits = str(cfg.get("moe_bits", "auto"))
        if moe_bits != "auto":
            add_opt("--moe-bits", moe_bits)
        add_opt("--hc-bits", str(int(cfg.get("hc_bits", 8))))
        head_bits = int(cfg.get("head_bits", 8))
        if head_bits != 8 or "--head-bits" in supported_flags:
            add_opt("--head-bits", str(head_bits))
        dflash_bits = str(cfg.get("dflash_bits", "auto"))
        if dflash_bits != "auto" or "--dflash-bits" in supported_flags:
            add_opt("--dflash-bits", dflash_bits)
        add_opt("--moe-batched", str(cfg.get("moe_batched", "grouped")))
        add_opt("--metal-runner", str(cfg.get("metal_runner", "mtl4")))
        add_opt("--max-batch", str(int(cfg.get("max_batch", 1))))

        return cmd, skipped

    def _stop_existing_engine(self) -> None:
        """Gracefully terminate managed process or verified external mometal serve on engine_port."""
        proc_to_stop: Optional[subprocess.Popen[str]] = None
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                proc_to_stop = self._proc

        if proc_to_stop is not None:
            try:
                proc_to_stop.terminate()
                proc_to_stop.wait(timeout=8.0)
            except subprocess.TimeoutExpired:
                proc_to_stop.kill()
                try:
                    proc_to_stop.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    pass
            except Exception:
                pass
            with self._lock:
                self._proc = None
                self._managed_args = []

        # Check if an adopted external mometal serve is still bound to engine_port
        ext = self._find_external_server()
        if ext:
            ext_pid = ext[0]
            try:
                os.kill(ext_pid, signal.SIGTERM)
            except ProcessLookupError:
                return
            except OSError:
                return
            deadline = time.time() + 8.0
            while time.time() < deadline:
                if not self._find_external_server():
                    return
                time.sleep(0.2)
            try:
                os.kill(ext_pid, signal.SIGKILL)
            except OSError:
                pass
            time.sleep(0.3)

    def _start_reload_async(
        self,
        cmd: List[str],
        desired_cfg: Dict[str, Any],
        skipped_flags: List[Dict[str, str]],
    ) -> bool:
        with self._lock:
            if self._boot.get("active"):
                return False
            self._reload_seq += 1
            seq = self._reload_seq
            self._desired_config = dict(desired_cfg)
            self._skipped_flags = list(skipped_flags)
            self._log_tail.clear()
            self._boot = {
                "active": True,
                "phase": "stopping",
                "progress_pct": 10,
                "message": f"Stopping engine on :{self.engine_port}…",
                "started_at": time.time(),
                "elapsed_s": 0.0,
                "last_error": None,
            }

        def _worker() -> None:
            try:
                self._stop_existing_engine()
                with self._lock:
                    if seq != self._reload_seq:
                        return
                    self._boot["phase"] = "launching"
                    self._boot["progress_pct"] = 22
                    self._boot["message"] = "Spawning mometal serve…"

                if not self.binary_path.is_file():
                    raise RuntimeError(f"mometal binary not found at {self.binary_path}")

                # Log to a file in a new session so the engine survives supervisor restarts
                # (no SIGPIPE on a dead parent) and is re-adopted on the next start.
                ENGINE_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
                open_flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
                fd = os.open(str(ENGINE_LOG_PATH), open_flags, 0o600)
                log_fh = os.fdopen(fd, "w", encoding="utf-8")
                try:
                    proc = subprocess.Popen(
                        cmd,
                        cwd=str(REPO_ROOT),
                        stdin=subprocess.DEVNULL,
                        stdout=log_fh,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                finally:
                    log_fh.close()
                with self._lock:
                    self._proc = proc
                    self._managed_args = list(cmd)
                    self._boot["phase"] = "loading"
                    self._boot["progress_pct"] = 32
                    self._boot["message"] = "Loading checkpoint weights & Metal pipelines…"

                def _iter_log_lines():
                    with ENGINE_LOG_PATH.open("r", encoding="utf-8", errors="replace") as fh:
                        buf = ""
                        while True:
                            chunk = fh.readline()
                            if chunk:
                                buf += chunk
                                if buf.endswith("\n"):
                                    yield buf
                                    buf = ""
                                continue
                            with self._lock:
                                done = seq != self._reload_seq or not self._boot.get("active")
                            if done or proc.poll() is not None:
                                return
                            time.sleep(0.15)

                def _drain_logs() -> None:
                    for raw_line in _iter_log_lines():
                        line = raw_line.rstrip("\r\n")
                        if not line:
                            continue
                        low = line.lower()
                        with self._lock:
                            self._log_tail.append(line)
                            if seq != self._reload_seq or not self._boot.get("active"):
                                continue
                            pct = int(self._boot.get("progress_pct", 32))
                            if "safetensor" in low or "loading" in low or "weights" in low:
                                self._boot["progress_pct"] = max(pct, 46)
                                self._boot["message"] = line[:96]
                            elif "hc" in low or "hyper" in low or "quant" in low:
                                self._boot["progress_pct"] = max(pct, 60)
                                self._boot["message"] = line[:96]
                            elif "ane" in low or "mlmodelc" in low or "coreml" in low:
                                self._boot["progress_pct"] = max(pct, 74)
                                self._boot["message"] = line[:96]
                            elif "dflash" in low or "draft" in low or "mtp" in low:
                                self._boot["progress_pct"] = max(pct, 84)
                                self._boot["message"] = line[:96]
                            elif "listen" in low or "serving" in low or "ready" in low:
                                self._boot["progress_pct"] = max(pct, 94)
                                self._boot["message"] = "Engine listening — running readiness probe…"

                log_thread = threading.Thread(target=_drain_logs, daemon=True)
                log_thread.start()

                deadline = time.time() + 180.0
                while time.time() < deadline:
                    with self._lock:
                        if seq != self._reload_seq:
                            return
                    rc = proc.poll()
                    if rc is not None:
                        with self._lock:
                            tail = " | ".join(list(self._log_tail)[-4:])
                        raise RuntimeError(f"mometal exited with code {rc}: {tail or 'no output'}")

                    code, _, _ = _http_json(f"{self.api_base}/v1/models", timeout=1.0)
                    if code == 200:
                        with self._lock:
                            if seq == self._reload_seq:
                                self._boot["active"] = False
                                self._boot["phase"] = "ready"
                                self._boot["progress_pct"] = 100
                                self._boot["message"] = "Engine online and ready."
                                self._boot["elapsed_s"] = round(
                                    time.time() - float(self._boot["started_at"] or time.time()), 1
                                )
                        return
                    time.sleep(0.35)

                raise RuntimeError("Timed out waiting for mometal serve to become ready (180s).")
            except Exception as exc:
                with self._lock:
                    if seq == self._reload_seq:
                        self._boot["active"] = False
                        self._boot["phase"] = "error"
                        self._boot["progress_pct"] = 0
                        self._boot["message"] = str(exc)
                        self._boot["last_error"] = str(exc)

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        return True

    def apply_config(self, patch: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        status = self.get_status()
        current_cfg = status["config"]
        desired_cfg, err = self.validate_and_normalize_patch(patch, current_cfg)
        if err or desired_cfg is None:
            return 400, {"ok": False, "error": err or "Invalid configuration."}

        force_reload = bool(patch.get("force_reload", False))
        dry_run = bool(patch.get("dry_run", False))

        if status["boot"].get("active") and not dry_run:
            return 409, {
                "ok": False,
                "error_type": "reload_in_progress",
                "error": "An engine reload is already in progress; wait for it to finish.",
            }

        # Compute changed keys
        changed_keys: List[str] = []
        for k in sorted(RUNTIME_MUTABLE_KEYS | LOAD_TIME_KEYS):
            if desired_cfg.get(k) != current_cfg.get(k):
                changed_keys.append(k)

        live_mutable = set(status.get("mutable_keys") or [])
        ane_loaded_now = bool(current_cfg.get("ane_loaded") or current_cfg.get("ane_models", "off") != "off")

        runtime_patch: Dict[str, Any] = {}
        reload_reasons: List[str] = []
        for k in changed_keys:
            if k == "ane_prefill_enabled" and not ane_loaded_now and desired_cfg.get("ane_models", "off") != "off":
                reload_reasons.append(k)
            elif k in RUNTIME_MUTABLE_KEYS and k in live_mutable:
                runtime_patch[k] = desired_cfg[k]
            else:
                reload_reasons.append(k)

        supported_flags = set(status.get("supported_flags") or [])
        cmd, skipped = self.build_cli_command(desired_cfg, supported_flags)

        if dry_run:
            return 200, {
                "ok": True,
                "mode": "dry_run",
                "changed_keys": changed_keys,
                "runtime_keys": sorted(runtime_patch.keys()),
                "reload_reasons": reload_reasons,
                "reload_required": bool(reload_reasons or force_reload),
                "skipped_flags": skipped,
                "command": cmd,
            }

        if not changed_keys and not force_reload and status["healthy"]:
            return 200, {
                "ok": True,
                "mode": "noop",
                "message": "Engine already matches requested configuration.",
                "reload_required": False,
                "skipped_flags": skipped,
                "status": status,
            }

        # Fast path: 0ms runtime hot-update via POST :8089/v1/engine/config
        if not force_reload and not reload_reasons and runtime_patch and status["engine_api_supported"] and status["healthy"]:
            t0 = time.time()
            code, resp_json, raw = _http_json(
                f"{self.api_base}/v1/engine/config",
                method="POST",
                payload=runtime_patch,
                timeout=3.0,
            )
            elapsed_ms = round((time.time() - t0) * 1000.0, 1)
            if code == 200:
                with self._lock:
                    self._desired_config.update(runtime_patch)
                return 200, {
                    "ok": True,
                    "mode": "runtime",
                    "elapsed_ms": elapsed_ms,
                    "applied": runtime_patch,
                    "reload_required": False,
                    "engine_response": resp_json,
                    "status": self.get_status(),
                }
            if code == 400:
                return 400, {
                    "ok": False,
                    "mode": "runtime_rejected",
                    "error": (resp_json or {}).get("error") or raw,
                }
            # 409 reload_required/unsupported -> fall through to reload check

        # Reload path: avoid pointless restart if older binary cannot honor any of the changed flags
        if not force_reload and status["healthy"]:
            cur_cmd, _ = self.build_cli_command(current_cfg, supported_flags)
            if cur_cmd == cmd:
                with self._lock:
                    self._desired_config = dict(desired_cfg)
                    self._skipped_flags = list(skipped)
                return 200, {
                    "ok": True,
                    "mode": "degraded",
                    "reloaded": False,
                    "reload_required": False,
                    "message": (
                        "Current mometal binary predates /v1/engine/config and these CLI flags. "
                        "Preferences saved; no restart needed until binary is rebuilt."
                    ),
                    "skipped_flags": skipped,
                    "status": self.get_status(),
                }

        lock = gpu_lock_info()
        if lock is not None:
            return 423, {
                "ok": False,
                "error_type": "gpu_locked",
                "error": f"GPU benchmark in progress ({lock}); engine restart refused. Retry when it finishes.",
            }

        if not status["healthy"] and not status["managed"] and not force_reload:
            return 409, {
                "ok": False,
                "error_type": "engine_offline",
                "error": (
                    f"No engine is running on :{self.engine_port} (it may have been stopped for a benchmark). "
                    "Confirm to start one with these settings."
                ),
            }

        started = self._start_reload_async(cmd, desired_cfg, skipped)
        if not started:
            return 409, {
                "ok": False,
                "error_type": "reload_in_progress",
                "error": "An engine reload is already in progress; wait for it to finish.",
            }
        return 202, {
            "ok": True,
            "mode": "reloading",
            "reloaded": True,
            "reload_required": True,
            "reload_reasons": reload_reasons or (["force_reload"] if force_reload else []),
            "skipped_flags": skipped,
            "status": self.get_status(),
        }

    def shutdown_managed(self) -> None:
        """Stop ONLY a mometal child process spawned by this supervisor."""
        with self._lock:
            proc = self._proc
            self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass


SUPERVISOR: Optional[EngineSupervisor] = None


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _allowed_hosts(self) -> Set[str]:
        port = int(getattr(self.server, "server_port", 8787))
        return {f"127.0.0.1:{port}", f"localhost:{port}"}

    def _allowed_origins(self) -> Set[str]:
        port = int(getattr(self.server, "server_port", 8787))
        return {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}

    def _is_valid_host(self) -> bool:
        host = (self.headers.get("Host") or "").strip().lower()
        return host in self._allowed_hosts()

    def _cors_origin(self) -> Optional[str]:
        origin = (self.headers.get("Origin") or "").strip().lower()
        if origin in self._allowed_origins():
            return origin
        return None

    def _check_api_guards(self, require_json: bool = False) -> Optional[str]:
        """Block DNS rebinding, cross-origin CSRF, and sandboxed-iframe Origin:null."""
        if not self._is_valid_host():
            return "Forbidden Host header."
        raw_origin = self.headers.get("Origin")
        if raw_origin is not None and self._cors_origin() is None:
            return "Forbidden Origin header."
        if require_json:
            ct = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if ct != "application/json":
                return "Content-Type must be application/json."
        return None

    def _send_json(self, status_code: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        origin = self._cors_origin()
        if origin:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        if not self._is_valid_host():
            self._send_json(403, {"ok": False, "error": "Forbidden Host header."})
            return
        self.send_response(204)
        origin = self._cors_origin()
        if origin:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Vary", "Origin")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path

        if path in ("/", "/index.html", "/chat_ui.html"):
            if not self._is_valid_host():
                self._send_json(403, {"ok": False, "error": "Forbidden Host header."})
                return
            body = HTML_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return

        if path.startswith("/api/"):
            guard_err = self._check_api_guards(require_json=False)
            if guard_err:
                self._send_json(403, {"ok": False, "error": guard_err})
                return

        if path == "/api/engine/status":
            assert SUPERVISOR is not None
            self._send_json(200, SUPERVISOR.get_status())
            return

        if path == "/api/engine/catalog":
            assert SUPERVISOR is not None
            sflags = SUPERVISOR.probe_supported_flags()
            cat = discover_catalog(sflags)
            cat["supported_flags"] = sorted(sflags)
            self._send_json(200, cat)
            return

        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path != "/api/engine/apply":
            self._send_json(404, {"error": "Not found"})
            return

        guard_err = self._check_api_guards(require_json=True)
        if guard_err:
            self._send_json(403, {"ok": False, "error": guard_err})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"ok": False, "error": "Invalid Content-Length."})
            return

        if length < 0 or length > MAX_POST_BYTES:
            self._send_json(413, {"ok": False, "error": "Payload too large."})
            return

        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_json(400, {"ok": False, "error": f"Invalid JSON: {exc}"})
            return

        assert SUPERVISOR is not None
        code, result = SUPERVISOR.apply_config(payload)
        self._send_json(code, result)

    def log_message(self, fmt: str, *args: object) -> None:
        return


def main() -> None:
    global SUPERVISOR
    ap = argparse.ArgumentParser(description="Qwen4-35B-A3B Execution Cockpit & Engine Supervisor")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--engine-host", default="127.0.0.1")
    ap.add_argument("--engine-port", type=int, default=8089)
    ap.add_argument("--mometal-bin", default=str(DEFAULT_MOMETAL_BIN))
    args = ap.parse_args()

    SUPERVISOR = EngineSupervisor(
        binary_path=pathlib.Path(args.mometal_bin).expanduser().resolve(),
        engine_host=args.engine_host,
        engine_port=args.engine_port,
    )

    class ReusableThreadingHTTPServer(http.server.ThreadingHTTPServer):
        allow_reuse_address = True

    srv = ReusableThreadingHTTPServer((args.host, args.port), Handler)
    print(
        f"Qwen4 Execution Cockpit serving at http://{args.host}:{args.port} "
        f"(supervising mometal at http://{args.engine_host}:{args.engine_port})",
        flush=True,
    )
    # A managed engine is deliberately left running when the supervisor exits;
    # the next supervisor start adopts it via the :engine_port listener.
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
