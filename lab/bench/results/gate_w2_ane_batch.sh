#!/usr/bin/env bash
set -euo pipefail
ROOT="/Users/dev/projects/rolottr/qwen4-m4-maxxing"
cd "$ROOT"
OUT="$ROOT/bench/results/w2_ane_batch"
mkdir -p "$OUT"
BIN="$ROOT/vendor/mometal/build/mometal"
MODEL="$ROOT/models/donedynamics-qwen4-mlx-4bit"
ANE="$ROOT/models/donedynamics-ane-f16-r256"
DFLASH="$(ls -dt "$HOME/.cache/huggingface/hub/models--incoai--Qwen4-35B-A3B-DFlash2/snapshots/"* | head -n 1)"

cleanup_lock() {
  rm -f "$ROOT/bench/.gpu_busy"
}
trap cleanup_lock EXIT

echo "bench-gate: w2_ane_batch (d7a4815)" > "$ROOT/bench/.gpu_busy"
pkill -f "mometal serve" 2>/dev/null || true
sleep 2

echo "=== SWAP START ===" | tee "$OUT/summary.log"
sysctl -n vm.swapusage | tee -a "$OUT/summary.log"

echo "=== 1. CTEST + MTL3 test_qwen4_batch (8/8) ===" | tee -a "$OUT/summary.log"
ctest --test-dir "$ROOT/vendor/mometal/build" --output-on-failure > "$OUT/ctest.log" 2>&1 || true
grep -E "Passed|Failed|Skipped|tests passed|\[FAIL\]" "$OUT/ctest.log" | tee -a "$OUT/summary.log"
MOMETAL_DISABLE_MTL4_QUEUE=1 "$ROOT/vendor/mometal/build/test_qwen4_batch" > "$OUT/batch_mtl3.log" 2>&1
echo "[test_qwen4_batch MTL3] $(tail -n 3 "$OUT/batch_mtl3.log" | tr '\n' ' ')" | tee -a "$OUT/summary.log"

echo "=== 2. START :8089 (--max-batch 4, ANE r256) ===" | tee -a "$OUT/summary.log"
nohup "$BIN" serve --model "$MODEL" --dflash "$DFLASH" --ane-models "$ANE" --ane-prefill on --kv-bits 8 --max-batch 4 --model-name "donedynamics/Qwen4-35B-A3B-MLX-4bit" --host 127.0.0.1 --port 8089 > "$OUT/serve_b4.log" 2>&1 &
for i in $(seq 1 80); do
  if curl -s -m 2 http://127.0.0.1:8089/v1/engine/info >/dev/null 2>&1; then break; fi
  sleep 0.5
done

echo "=== 3. SMOKE + STRESS PROBE (16k cold & warm TTFT) ===" | tee -a "$OUT/summary.log"
python3 scripts/smoke_prompt.py --url http://127.0.0.1:8089/v1/chat/completions --model "donedynamics/Qwen4-35B-A3B-MLX-4bit" --json-out bench/results/w2_ane_smoke.json | tee -a "$OUT/summary.log"
python3 scripts/stress_probe.py --url http://127.0.0.1:8089/v1/chat/completions --model "donedynamics/Qwen4-35B-A3B-MLX-4bit" --json-out bench/results/w2_ane_stress.json | tee -a "$OUT/summary.log"

echo "=== 4. CONCURRENT BATCHED SPEC DECODE (B=1,2,4 T=0 & T=0.7 pp=1.5) ===" | tee -a "$OUT/summary.log"
python3 - <<'PY' "$OUT/conc_batch_spec.json" | tee -a "$OUT/summary.log"
import concurrent.futures, json, sys, time, urllib.request
URL = "http://127.0.0.1:8089/v1/chat/completions"
MODEL = "donedynamics/Qwen4-35B-A3B-MLX-4bit"
PROMPTS = [
    "Write a C++20 lock-free SPSC ring buffer with acquire/release atomics and unit test.",
    "Write a Python asyncio rate limiter using token bucket with burst support and tests.",
    "Write a Rust B-tree node split implementation with clear invariants and doc comments.",
    "Write a Metal compute kernel for parallel prefix sum (Blelloch scan) with threadgroup sync.",
]
def one(idx, temp, pp):
    body = json.dumps({"model": MODEL, "temperature": temp, "presence_penalty": pp, "max_tokens": 256,
                       "reasoning_effort": "low", "stream": True, "stream_options": {"include_usage": True},
                       "messages": [{"role": "user", "content": PROMPTS[idx]}]}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); t1 = None; toks = 0; txt = []
    with urllib.request.urlopen(req, timeout=180) as r:
        for raw in r:
            s = raw.decode("utf-8", "replace").strip()
            if not s.startswith("data:") or s == "data: [DONE]": continue
            d = json.loads(s[5:])
            ch = d.get("choices") or []
            if ch:
                c = ch[0].get("delta") or {}
                piece = c.get("content") or c.get("reasoning_content") or ""
                if piece:
                    if t1 is None: t1 = time.perf_counter()
                    txt.append(piece)
            if d.get("usage"): toks = d["usage"].get("completion_tokens", toks)
    t2 = time.perf_counter()
    return {"idx": idx, "toks": toks, "ttft_ms": round(((t1 or t2)-t0)*1000, 1),
            "dec_s": round(t2-(t1 or t0), 3), "wall_s": round(t2-t0, 3), "chars": len("".join(txt)), "head": "".join(txt)[:70]}
out = {}
for mode, temp, pp in (("T0", 0.0, 0.0), ("T07_pp15", 0.7, 1.5)):
    for B in (1, 2, 4):
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=B) as ex:
            res = list(ex.map(lambda i: one(i, temp, pp), range(B)))
        wall = time.perf_counter() - t0
        tot = sum(r["toks"] for r in res)
        dec_span = max(r["dec_s"] for r in res)
        key = f"{mode}_B{B}"
        out[key] = {"mode": mode, "B": B, "wall_s": round(wall, 3), "total_toks": tot,
                    "agg_e2e_tok_s": round(tot/wall, 1), "agg_dec_tok_s": round(tot/dec_span, 1), "streams": res}
        print(f"  [{key:11s}] toks={tot:4d} wall={wall:.2f}s agg_e2e={tot/wall:5.1f} tok/s agg_dec={tot/dec_span:5.1f} tok/s ttft={[r['ttft_ms'] for r in res]}")
json.dump(out, open(sys.argv[1], "w"), indent=2)
PY

echo "=== 5. BENCH_CONCURRENCY.PY ===" | tee -a "$OUT/summary.log"
python3 scripts/bench_concurrency.py --url http://127.0.0.1:8089/v1/chat/completions --model "donedynamics/Qwen4-35B-A3B-MLX-4bit" --json-out bench/results/w2_ane_conc.json | tee -a "$OUT/summary.log"

echo "=== SWAP END ===" | tee -a "$OUT/summary.log"
sysctl -n vm.swapusage | tee -a "$OUT/summary.log"
echo "W2_ANE_BATCH_GATE_DONE" | tee -a "$OUT/summary.log"
