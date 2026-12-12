#!/usr/bin/env python3
"""Run a quick multi-workload stress benchmark against an OpenAI-compatible Qwen4 server."""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
import urllib.request

ENGINE_DIR = "vendor/mometal" if os.path.isdir("vendor/mometal/src") else ".."


def get_macos_swap_gib() -> float:
    out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).strip()
    parts = out.split("used =")
    if len(parts) < 2:
        return -1.0
    used_str = parts[1].strip().split()[0]
    if used_str.endswith("M"):
        return float(used_str[:-1]) / 1024.0
    if used_str.endswith("G"):
        return float(used_str[:-1])
    return 0.0


def get_engine_pid() -> int | None:
    for pat in ("engine/splash serve-native", "engine/pulsar serve-native", "mometal serve"):
        try:
            out = subprocess.check_output(["pgrep", "-f", pat], text=True).strip()
            if out:
                return int(out.splitlines()[0])
        except Exception:
            pass
    return None


def get_phys_footprint_gib(pid: int | None) -> float | None:
    if not pid:
        return None
    try:
        out = subprocess.check_output(["footprint", "-p", str(pid)], text=True, stderr=subprocess.DEVNULL)
        for line in out.splitlines():
            if "phys_footprint:" in line:
                val = line.split("phys_footprint:")[1].strip().split()
                num = float(val[0])
                unit = val[1].upper() if len(val) > 1 else "B"
                mult = {"B": 1 / 1024**3, "KB": 1 / 1024**2, "MB": 1 / 1024, "GB": 1.0, "K": 1 / 1024**2, "M": 1 / 1024, "G": 1.0}.get(unit, 1.0)
                return num * mult
    except Exception:
        pass
    return None


def build_codebase_blob(target_chars: int) -> str:
    paths = sorted(glob.glob(f"{ENGINE_DIR}/src/models/qwen4/*") + glob.glob(f"{ENGINE_DIR}/src/core/*"))
    chunks: list[str] = []
    total = 0
    for p in paths:
        if not os.path.isfile(p):
            continue
        with open(p, "r", errors="replace") as f:
            txt = f.read()
        entry = f"\n// ===== FILE: {p} =====\n{txt}\n"
        if total + len(entry) > target_chars:
            remaining = max(0, target_chars - total)
            if remaining > 500:
                chunks.append(entry[:remaining])
            break
        chunks.append(entry)
        total += len(entry)
    return "".join(chunks)


def run_case(url: str, model: str, name: str, messages: list[dict], *, max_tokens: int,
             temperature: float, top_p: float = 0.95, presence_penalty: float = 0.0,
             reasoning_effort: str = "low") -> dict:
    payload: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": reasoning_effort,
    }
    if temperature > 0.0:
        payload["top_p"] = top_p
    if presence_penalty != 0.0:
        payload["presence_penalty"] = presence_penalty

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    swap_before = get_macos_swap_gib()
    t0 = time.perf_counter()
    t_first = None
    content_chars = 0
    reasoning_chars = 0
    usage = None
    timings = None
    finish_reason = None

    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            ds = line[5:].strip()
            if ds == "[DONE]":
                break
            obj = json.loads(ds)
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("timings"):
                timings = obj["timings"]
            choices = obj.get("choices") or []
            if choices:
                if choices[0].get("finish_reason"):
                    finish_reason = choices[0]["finish_reason"]
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or ""
                rtxt = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if (txt or rtxt) and t_first is None:
                    t_first = time.perf_counter()
                content_chars += len(txt)
                reasoning_chars += len(rtxt)

    t_end = time.perf_counter()
    swap_after = get_macos_swap_gib()
    ttft_ms = (t_first - t0) * 1000.0 if t_first else -1.0
    gen_s = (t_end - t_first) if t_first else (t_end - t0)

    t = timings or {}
    u = usage or {}
    prompt_n = t.get("prompt_n") or u.get("prompt_tokens") or 0
    cache_n = t.get("cache_n") or 0
    pred_n = t.get("predicted_n") or u.get("completion_tokens") or 0
    prefill_tps = t.get("prompt_per_second") or 0.0
    decode_tps = t.get("predicted_per_second") or ((pred_n - 1) / gen_s if gen_s > 0 and pred_n > 1 else 0.0)
    draft_n = t.get("draft_n") or 0
    draft_acc = t.get("draft_n_accepted") or 0
    verify_steps = max(1, pred_n - draft_acc)
    tok_per_step = pred_n / verify_steps if pred_n else 0.0
    acc_pct = (100.0 * draft_acc / draft_n) if draft_n else 0.0

    rec = {
        "name": name,
        "temperature": temperature,
        "presence_penalty": presence_penalty,
        "reasoning_effort": reasoning_effort,
        "prompt_tokens": prompt_n,
        "cache_tokens": cache_n,
        "completion_tokens": pred_n,
        "finish_reason": finish_reason,
        "reasoning_chars": reasoning_chars,
        "content_chars": content_chars,
        "ttft_ms": round(ttft_ms, 1),
        "prefill_tok_s": round(prefill_tps, 1),
        "decode_tok_s": round(decode_tps, 1),
        "tok_per_step": round(tok_per_step, 2),
        "draft_accept_pct": round(acc_pct, 1),
        "draft_n": draft_n,
        "draft_n_accepted": draft_acc,
        "swap_delta_gib": round(swap_after - swap_before, 3),
        "timings": timings,
    }
    print(
        f"[{name:24s}] ctx={prompt_n:5d} (cache={cache_n:5d}) | out={pred_n:4d} ({finish_reason}) | "
        f"TTFT={ttft_ms:7.1f}ms | prefill={prefill_tps:6.1f} | decode={decode_tps:5.1f} tok/s | "
        f"{tok_per_step:.2f} tok/step ({acc_pct:.1f}% acc) | dSwap={swap_after - swap_before:+.3f}GiB",
        flush=True,
    )
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8088/v1/chat/completions")
    ap.add_argument("--model", default="donedynamics/Qwen4-35B-A3B-MLX-4bit")
    ap.add_argument("--json-out", default="bench/results/stress_splash_donedynamics.json")
    args = ap.parse_args()

    # ~16k tokens of real C++/Obj-C++ code (~3.7 chars/tok -> ~60k chars)
    blob_16k = build_codebase_blob(60000)
    with open(f"{ENGINE_DIR}/src/models/qwen4/qwen4_parts.hpp", "r") as f:
        parts_hpp = f.read()

    cases = [
        (
            "1a_high_reason_pp15",
            [{"role": "user", "content": (
                "Design a lock-free single-producer single-consumer (SPSC) ring buffer in C++20 "
                "using std::atomic with exact acquire/release memory ordering, cache-line padding "
                "to prevent false sharing, and batch pop/push. Explain why each memory order is minimal."
            )}],
            dict(max_tokens=2048, temperature=0.7, top_p=0.95, presence_penalty=1.5, reasoning_effort="high"),
        ),
        (
            "1b_high_reason_pp0",
            [{"role": "user", "content": (
                "Design a lock-free single-producer single-consumer (SPSC) ring buffer in C++20 "
                "using std::atomic with exact acquire/release memory ordering, cache-line padding "
                "to prevent false sharing, and batch pop/push. Explain why each memory order is minimal."
            )}],
            dict(max_tokens=2048, temperature=0.7, top_p=0.95, presence_penalty=0.0, reasoning_effort="high"),
        ),
        (
            "2_prose_sampled_pp15",
            [{"role": "user", "content": (
                "Write a vivid, original short essay (~500 words) comparing how Renaissance shipbuilders "
                "and modern GPU kernel engineers manage structural constraints, material defects, and "
                "margins of safety. Avoid cliches and bullet lists."
            )}],
            dict(max_tokens=900, temperature=0.7, top_p=0.95, presence_penalty=1.5, reasoning_effort="low"),
        ),
        (
            "3_code_edit_2k",
            [{"role": "user", "content": (
                "Rewrite the following header completely, adding support for variable quantization "
                "group_size (32 or 64) and bits (4 or 8) in Q4W and load_q4w, keeping all other "
                "structs, comments, and declarations intact:\n\n```cpp\n" + parts_hpp + "\n```"
            )}],
            dict(max_tokens=1536, temperature=0.0, reasoning_effort="low"),
        ),
        (
            "4_16k_cold_prefill",
            [
                {"role": "system", "content": "You are an expert C++/Metal systems engineer analyzing a codebase."},
                {"role": "user", "content": (
                    "Here are source files from a Metal inference engine:\n" + blob_16k +
                    "\n\nTask: List every place where quantization group size (64) or 4-bit width is "
                    "hardcoded across these files, cite the exact function/struct names, and outline a "
                    "minimal migration plan to support group_size=32 and 8-bit lm_head."
                )},
            ],
            dict(max_tokens=1024, temperature=0.7, top_p=0.95, presence_penalty=1.5, reasoning_effort="low"),
        ),
        (
            "5_16k_warm_cache_hit",
            [
                {"role": "system", "content": "You are an expert C++/Metal systems engineer analyzing a codebase."},
                {"role": "user", "content": (
                    "Here are source files from a Metal inference engine:\n" + blob_16k +
                    "\n\nTask: Now summarize how the GDN state and QSA KV cache are laid out and managed "
                    "in these files in 8 concise bullet points."
                )},
            ],
            dict(max_tokens=768, temperature=0.7, top_p=0.95, presence_penalty=1.5, reasoning_effort="low"),
        ),
    ]

    results = []
    for name, msgs, kw in cases:
        results.append(run_case(args.url, args.model, name, msgs, **kw))

    pid = get_engine_pid()
    fp = get_phys_footprint_gib(pid)
    out = {
        "model": args.model,
        "engine_pid": pid,
        "engine_phys_footprint_gib": round(fp, 2) if fp is not None else None,
        "cases": results,
    }
    with open(args.json_out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nEngine phys_footprint after 16k run: {fp:.2f} GiB" if fp else "")
    print(f"Saved results to {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
