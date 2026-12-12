#!/usr/bin/env python3
"""Phase 0 Decision Gate & Multi-Agent Concurrency Benchmark (B=1 ctx=2k/16k T=0, plus B=1,4,8 at ctx=16k)."""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import json
import math
import os
import statistics
import subprocess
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


def get_engine_footprint_gib() -> tuple[int | None, float | None]:
    for pat in ("engine/splash serve-native", "engine/pulsar serve-native", "mometal serve", "llama-server"):
        try:
            out = subprocess.check_output(["pgrep", "-f", pat], text=True).strip()
            if not out:
                continue
            pid = int(out.splitlines()[0])
            fp_out = subprocess.check_output(["footprint", "-p", str(pid)], text=True, stderr=subprocess.DEVNULL)
            for line in fp_out.splitlines():
                if "phys_footprint:" in line:
                    val = line.split("phys_footprint:")[1].strip().split()
                    num = float(val[0])
                    unit = val[1].upper() if len(val) > 1 else "B"
                    mult = {"B": 1 / 1024**3, "KB": 1 / 1024**2, "MB": 1 / 1024, "GB": 1.0,
                            "K": 1 / 1024**2, "M": 1 / 1024, "G": 1.0}.get(unit, 1.0)
                    return pid, round(num * mult, 2)
            return pid, None
        except Exception:
            pass
    return None, None


def load_code_files() -> list[tuple[str, str]]:
    paths = sorted(
        glob.glob(f"{ENGINE_DIR}/src/models/qwen4/*")
        + glob.glob(f"{ENGINE_DIR}/src/core/*")
        + glob.glob(f"{ENGINE_DIR}/src/blocks/*")
        + glob.glob(f"{ENGINE_DIR}/src/spec/*")
    )
    out = []
    for p in paths:
        if os.path.isfile(p):
            with open(p, "r", errors="replace") as f:
                out.append((p, f.read()))
    return out


def build_blob(files: list[tuple[str, str]], target_chars: int, start_idx: int = 0) -> str:
    n = len(files)
    chunks: list[str] = []
    total = 0
    for step in range(n):
        p, txt = files[(start_idx + step) % n]
        entry = f"\n// ===== FILE: {p} =====\n{txt}\n"
        if total + len(entry) > target_chars:
            rem = max(0, target_chars - total)
            if rem > 400:
                chunks.append(entry[:rem])
            break
        chunks.append(entry)
        total += len(entry)
    return "".join(chunks)


def send_one(url: str, model: str, messages: list[dict], *, max_tokens: int,
             temperature: float, presence_penalty: float, reasoning_effort: str) -> dict:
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
        payload["top_p"] = 0.95
    if presence_penalty != 0.0:
        payload["presence_penalty"] = presence_penalty

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    t_first = None
    chunks = 0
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
                if (delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning")):
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks += 1

    t_end = time.perf_counter()
    t = timings or {}
    u = usage or {}
    prompt_n = t.get("prompt_n") or u.get("prompt_tokens") or 0
    pred_n = t.get("predicted_n") or u.get("completion_tokens") or chunks
    ttft_s = (t_first - t0) if t_first else (t_end - t0)
    decode_s = (t_end - t_first) if t_first else (t_end - t0)
    decode_tps = t.get("predicted_per_second") or ((pred_n - 1) / decode_s if decode_s > 0 and pred_n > 1 else 0.0)
    return {
        "prompt_tokens": prompt_n,
        "cache_tokens": t.get("cache_n") or 0,
        "completion_tokens": pred_n,
        "finish_reason": finish_reason,
        "t0": t0,
        "t_first": t_first or t0,
        "t_end": t_end,
        "ttft_ms": round(ttft_s * 1000.0, 1),
        "decode_s": round(decode_s, 3),
        "decode_tok_s": round(decode_tps, 1),
        "prefill_tok_s": round(t.get("prompt_per_second") or 0.0, 1),
    }


def run_batch(url: str, model: str, label: str, req_messages: list[list[dict]], *,
              max_tokens: int, temperature: float, presence_penalty: float, reasoning_effort: str) -> dict:
    B = len(req_messages)
    swap0 = get_macos_swap_gib()
    wall0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=B) as ex:
        futs = [
            ex.submit(
                send_one, url, model, msgs,
                max_tokens=max_tokens, temperature=temperature,
                presence_penalty=presence_penalty, reasoning_effort=reasoning_effort,
            )
            for msgs in req_messages
        ]
        res = [f.result() for f in futs]
    wall_end = time.perf_counter()
    swap1 = get_macos_swap_gib()
    pid, fp = get_engine_footprint_gib()

    total_out = sum(r["completion_tokens"] for r in res)
    wall_s = wall_end - wall0
    first_tok_min = min(r["t_first"] for r in res)
    first_tok_max = max(r["t_first"] for r in res)
    decode_span_s = max(1e-6, wall_end - first_tok_min)
    agg_decode_tps = total_out / decode_span_s
    agg_e2e_tps = total_out / wall_s
    per_stream_med = statistics.median([r["decode_tok_s"] for r in res])
    ttft_med = statistics.median([r["ttft_ms"] for r in res])
    ttft_max = max(r["ttft_ms"] for r in res)

    summary = {
        "label": label,
        "B": B,
        "prompt_tokens_avg": round(sum(r["prompt_tokens"] for r in res) / B, 1),
        "cache_tokens_avg": round(sum(r["cache_tokens"] for r in res) / B, 1),
        "total_completion_tokens": total_out,
        "wall_s": round(wall_s, 2),
        "decode_span_s": round(decode_span_s, 2),
        "agg_decode_tok_s": round(agg_decode_tps, 1),
        "agg_e2e_tok_s": round(agg_e2e_tps, 1),
        "per_stream_med_tok_s": round(per_stream_med, 1),
        "ttft_med_ms": round(ttft_med, 1),
        "ttft_max_ms": round(ttft_max, 1),
        "swap_delta_gib": round(swap1 - swap0, 3),
        "engine_phys_footprint_gib": fp,
        "streams": [{k: v for k, v in r.items() if k not in ("t0", "t_first", "t_end")} for r in res],
    }
    print(
        f"[{label:22s}] B={B} ctx~{summary['prompt_tokens_avg']:7.0f} (cache~{summary['cache_tokens_avg']:6.0f}) | "
        f"out={total_out:4d} | wall={wall_s:6.2f}s | TTFT med={ttft_med:7.0f}ms max={ttft_max:7.0f}ms | "
        f"agg_decode={agg_decode_tps:6.1f} tok/s (per-stream med {per_stream_med:5.1f}) | "
        f"fp={fp}GiB dSwap={swap1 - swap0:+.3f}GiB",
        flush=True,
    )
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8088/v1/chat/completions")
    ap.add_argument("--model", required=True)
    ap.add_argument("--skip-concurrency", action="store_true")
    ap.add_argument("--json-out", required=True)
    args = ap.parse_args()

    files = load_code_files()
    blob_2k = build_blob(files, 7200, start_idx=0)    # ~2k tokens
    blob_16k = build_blob(files, 56000, start_idx=0)  # ~16k tokens

    gate_tasks = [
        "Write a clean C++20 implementation of a bounded ring-buffer work queue with unit tests based on the coding style above.",
        "Implement a lock-free stats collector class in C++20 matching the conventions in the codebase above, with thread-safe snapshots.",
    ]

    results: dict = {"model": args.model, "url": args.url, "runs": []}

    # 1. Phase 0 Decision Gate B=1 T=0 coding at ctx=2k and ctx=16k
    r_2k = run_batch(
        args.url, args.model, "gate_b1_2k_t0",
        [[{"role": "system", "content": "You are an expert C++20 systems engineer."},
          {"role": "user", "content": blob_2k + "\n\n" + gate_tasks[0]}]],
        max_tokens=512, temperature=0.0, presence_penalty=0.0, reasoning_effort="low",
    )
    r_16k = run_batch(
        args.url, args.model, "gate_b1_16k_t0",
        [[{"role": "system", "content": "You are an expert C++20 systems engineer."},
          {"role": "user", "content": blob_16k + "\n\n" + gate_tasks[1]}]],
        max_tokens=512, temperature=0.0, presence_penalty=0.0, reasoning_effort="low",
    )
    s_gate = math.sqrt(max(1e-6, r_2k["per_stream_med_tok_s"] * r_16k["per_stream_med_tok_s"]))
    results["runs"].extend([r_2k, r_16k])
    results["S_gate_b1_t0_geomean"] = round(s_gate, 2)
    print(f"--> Phase 0 B=1 T=0 coding geo-mean (ctx=2k & 16k): {s_gate:.2f} tok/s\n", flush=True)

    if not args.skip_concurrency:
        # 2. Multi-agent concurrency at ctx=16k:
        #    (a) Shared 14k repo prefix + distinct 2k per-agent file/task (realistic multi-agent on same repo)
        #    (b) Fully distinct 16k prefixes (worst-case unshared KV/prefill)
        shared_repo = build_blob(files, 48000, start_idx=2)
        agent_questions = [
            "Audit all memory allocation lifetimes and propose a zero-copy refactor with C++20 code.",
            "Write a benchmark harness function that profiles every Metal command encoder pass cleanly.",
            "Identify all potential race conditions in concurrent request handling and write the fix.",
            "Design a deterministic unit test suite for numerical parity checking across precisions.",
            "Write a clean JSON serializer for runtime telemetry counters matching this style.",
            "Refactor the configuration parser to validate bounds and emit structured error messages.",
            "Implement an LRU eviction policy for cached prefix snapshots with hard byte budgets.",
            "Add structured logging and cancellation checkpoints for long prefill operations.",
        ]

        # Prewarm shared repo prefix once with a tiny 1-token request so B=4 / B=8 shared tests measure decode concurrency!
        _ = send_one(
            args.url, args.model,
            [{"role": "system", "content": "You are a coding agent working on this repository:\n" + shared_repo},
             {"role": "user", "content": "Reply with OK."}],
            max_tokens=4, temperature=0.0, presence_penalty=0.0, reasoning_effort="low",
        )

        for B in (4, 8):
            reqs_shared = []
            for i in range(B):
                extra_file = build_blob(files, 7000, start_idx=(i * 3) % len(files))
                reqs_shared.append([
                    {"role": "system", "content": "You are a coding agent working on this repository:\n" + shared_repo},
                    {"role": "user", "content": f"Agent #{i+1} focus file:\n{extra_file}\n\nTask: {agent_questions[i]}"},
                ])
            results["runs"].append(run_batch(
                args.url, args.model, f"conc_b{B}_16k_shared",
                reqs_shared, max_tokens=512, temperature=0.7, presence_penalty=1.5, reasoning_effort="low",
            ))

        # Distinct 16k prefixes at B=8 (unshared worst case, T=0 for pure throughput comparison)
        reqs_distinct = []
        for i in range(8):
            uniq_blob = build_blob(files, 55000, start_idx=(i * 4) % len(files))
            reqs_distinct.append([
                {"role": "system", "content": f"You are coding agent #{i+1}."},
                {"role": "user", "content": uniq_blob + "\n\nTask: " + agent_questions[i]},
            ])
        results["runs"].append(run_batch(
            args.url, args.model, "conc_b8_16k_distinct",
            reqs_distinct, max_tokens=512, temperature=0.0, presence_penalty=0.0, reasoning_effort="low",
        ))

    with open(args.json_out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
