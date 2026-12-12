#!/usr/bin/env python3
"""Send a single streaming coding prompt to an OpenAI-compatible server and report latency, tok/s, and memory."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request


DEFAULT_PROMPT = (
    "Write a concise, bug-free C++20 LRU cache class template `LruCache<K, V>` "
    "with O(1) `get`, `put`, and `erase`, plus a brief complexity summary."
)


def get_macos_swap_gib() -> float:
    out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).strip()
    # Example: total = 0.00M  used = 0.00M  free = 0.00M  (encrypted)
    for tok in out.split():
        pass
    parts = out.split("used =")
    if len(parts) < 2:
        return -1.0
    used_str = parts[1].strip().split()[0]
    if used_str.endswith("M"):
        return float(used_str[:-1]) / 1024.0
    if used_str.endswith("G"):
        return float(used_str[:-1])
    return 0.0


def get_pid_footprint_gib(pid: int | None) -> tuple[float | None, float | None]:
    if not pid:
        return None, None
    rss_gib = None
    phys_gib = None
    try:
        rss_kb = int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip())
        rss_gib = rss_kb / (1024.0 * 1024.0)
    except Exception:
        pass
    try:
        out = subprocess.check_output(["footprint", "-p", str(pid)], text=True, stderr=subprocess.DEVNULL)
        for line in out.splitlines():
            if "phys_footprint:" in line:
                val = line.split("phys_footprint:")[1].strip().split()
                num = float(val[0])
                unit = val[1].upper() if len(val) > 1 else "B"
                mult = {"B": 1 / 1024**3, "KB": 1 / 1024**2, "MB": 1 / 1024, "GB": 1.0, "K": 1 / 1024**2, "M": 1 / 1024, "G": 1.0}.get(unit, 1.0)
                phys_gib = num * mult
                break
    except Exception:
        pass
    return rss_gib, phys_gib


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions")
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--reasoning-effort", default="none", help="Set to empty string to omit")
    ap.add_argument("--server-pid", type=int, default=None)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": args.prompt}],
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if args.reasoning_effort:
        payload["reasoning_effort"] = args.reasoning_effort

    req = urllib.request.Request(
        args.url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t0 = time.perf_counter()
    t_first = None
    chunks = 0
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage = None
    timings = None

    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            obj = json.loads(data_str)
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("timings"):
                timings = obj["timings"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or ""
                rtxt = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if (txt or rtxt) and t_first is None:
                    t_first = time.perf_counter()
                if txt:
                    content_parts.append(txt)
                    sys.stdout.write(txt)
                    sys.stdout.flush()
                    chunks += 1
                elif rtxt:
                    reasoning_parts.append(rtxt)
                    chunks += 1

    t_end = time.perf_counter()
    print("\n")

    ttft_ms = (t_first - t0) * 1000.0 if t_first else -1.0
    gen_s = (t_end - t_first) if t_first else (t_end - t0)
    total_s = t_end - t0

    comp_tokens = (usage or {}).get("completion_tokens") or chunks
    prompt_tokens = (usage or {}).get("prompt_tokens")
    decode_tps = (comp_tokens - 1) / gen_s if (gen_s > 0 and comp_tokens > 1) else (comp_tokens / total_s if total_s > 0 else 0.0)
    e2e_tps = comp_tokens / total_s if total_s > 0 else 0.0

    swap_gib = get_macos_swap_gib()
    rss_gib, phys_gib = get_pid_footprint_gib(args.server_pid)

    summary = {
        "model": args.model,
        "url": args.url,
        "temperature": args.temperature,
        "reasoning_effort": args.reasoning_effort,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": comp_tokens,
        "ttft_ms": round(ttft_ms, 2),
        "decode_s": round(gen_s, 3),
        "total_s": round(total_s, 3),
        "decode_tok_s": round(decode_tps, 2),
        "e2e_tok_s": round(e2e_tps, 2),
        "macos_swap_gib": round(swap_gib, 3),
        "server_rss_gib": round(rss_gib, 2) if rss_gib is not None else None,
        "server_phys_footprint_gib": round(phys_gib, 2) if phys_gib is not None else None,
        "usage": usage,
        "timings": timings,
    }

    print("=== Smoke Prompt Metrics ===")
    print(f"Prompt tokens     : {prompt_tokens}")
    print(f"Completion tokens : {comp_tokens}")
    print(f"TTFT              : {ttft_ms:.1f} ms")
    print(f"Decode speed      : {decode_tps:.1f} tok/s  (e2e {e2e_tps:.1f} tok/s, {total_s:.2f} s total)")
    print(f"macOS swap used   : {swap_gib:.3f} GiB")
    if rss_gib is not None:
        print(f"Server RSS        : {rss_gib:.2f} GiB")
    if phys_gib is not None:
        print(f"Server footprint  : {phys_gib:.2f} GiB")
    if timings:
        print(f"Server timings    : {json.dumps(timings)}")

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"Saved metrics to {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
