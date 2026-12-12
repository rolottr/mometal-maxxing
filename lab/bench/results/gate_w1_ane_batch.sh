#!/usr/bin/env bash
set -euo pipefail
ROOT="/Users/dev/projects/rolottr/qwen4-m4-maxxing"
cd "$ROOT"
OUT="$ROOT/bench/results/w1_ane_batch"
mkdir -p "$OUT"
BIN="$ROOT/vendor/mometal/build/mometal"
MODEL="$ROOT/models/donedynamics-qwen4-mlx-4bit"
ANE="$ROOT/models/donedynamics-ane-f16-r256"
DFLASH="$(ls -dt "$HOME/.cache/huggingface/hub/models--incoai--Qwen4-35B-A3B-DFlash2/snapshots/"* | head -n 1)"

cleanup_lock() {
  rm -f "$ROOT/bench/.gpu_busy"
}
trap cleanup_lock EXIT

echo "bench-gate: w1_ane_batch (62bb278)" > "$ROOT/bench/.gpu_busy"
pkill -f "mometal serve" 2>/dev/null || true
sleep 2

echo "=== SWAP START ===" | tee "$OUT/summary.log"
sysctl -n vm.swapusage | tee -a "$OUT/summary.log"

echo "=== 1. CTEST + MTL3 test_qwen4_batch + test_qwen4_ane_packs ===" | tee -a "$OUT/summary.log"
ctest --test-dir "$ROOT/vendor/mometal/build" --output-on-failure > "$OUT/ctest.log" 2>&1 || true
grep -E "Passed|Failed|Skipped|tests passed|\[FAIL\]" "$OUT/ctest.log" | tee -a "$OUT/summary.log"
MOMETAL_DISABLE_MTL4_QUEUE=1 "$ROOT/vendor/mometal/build/test_qwen4_batch" > "$OUT/batch_mtl3.log" 2>&1
echo "[test_qwen4_batch MTL3] $(tail -n 3 "$OUT/batch_mtl3.log" | tr '\n' ' ')" | tee -a "$OUT/summary.log"
"$ROOT/vendor/mometal/build/test_qwen4_ane_packs" --model "$MODEL" --ane "$ANE" > "$OUT/ane_packs.log" 2>&1 || "$ROOT/vendor/mometal/build/test_qwen4_ane_packs" "$MODEL" "$ANE" > "$OUT/ane_packs.log" 2>&1 || true
echo "[test_qwen4_ane_packs] $(tail -n 5 "$OUT/ane_packs.log" | tr '\n' ' ')" | tee -a "$OUT/summary.log"

echo "=== 2. 16K COLD PREFILL (ANE ON vs OFF, run_triple tail) + EVAL-PPL ===" | tee -a "$OUT/summary.log"
MOMETAL_QWEN4_ANE_PROFILE=1 "$BIN" bench "$MODEL" --ane-models "$ANE" --ane-prefill on --no-dflash --mtp off --kv-bits 8 --prompt-tokens 16384 --gen-tokens 8 > "$OUT/bench_16k_ane_on.log" 2>&1
grep -E "ANE prefill:|ane profile|Prefill:|Decode:" "$OUT/bench_16k_ane_on.log" | tee -a "$OUT/summary.log"
"$BIN" bench "$MODEL" --ane-models "$ANE" --ane-prefill off --no-dflash --mtp off --kv-bits 8 --prompt-tokens 16384 --gen-tokens 8 > "$OUT/bench_16k_ane_off.log" 2>&1
grep -E "ANE prefill:|Prefill:|Decode:" "$OUT/bench_16k_ane_off.log" | tee -a "$OUT/summary.log"

"$BIN" eval-ppl "$MODEL" --ane-models off --no-dflash --mtp off --kv-bits 8 --tokens-file bench/results/eval_512_tokens.csv --prefix-len 512 --eval-ref bench/results/ref_gpu_512.bin > "$OUT/ppl_512_gpu.log" 2>&1
echo "[eval-ppl 512 GPU] $(tail -n 1 "$OUT/ppl_512_gpu.log")" | tee -a "$OUT/summary.log"
"$BIN" eval-ppl "$MODEL" --ane-models "$ANE" --ane-prefill on --no-dflash --mtp off --kv-bits 8 --tokens-file bench/results/eval_16k_tokens.csv --prefix-len 16384 --eval-ref bench/results/ref_gpu_16k.bin > "$OUT/ppl_16k_ane.log" 2>&1
echo "[eval-ppl 16k ANE] $(tail -n 1 "$OUT/ppl_16k_ane.log")" | tee -a "$OUT/summary.log"

start_srv() {
  local mb="$1"
  local logf="$2"
  pkill -f "mometal serve" 2>/dev/null || true
  sleep 2
  nohup "$BIN" serve --model "$MODEL" --dflash "$DFLASH" --ane-models "$ANE" --ane-prefill on --kv-bits 8 --max-batch "$mb" --model-name "donedynamics/Qwen4-35B-A3B-MLX-4bit" --host 127.0.0.1 --port 8089 > "$logf" 2>&1 &
  for i in $(seq 1 80); do
    if curl -s -m 2 http://127.0.0.1:8089/v1/engine/info >/dev/null 2>&1; then return 0; fi
    sleep 0.5
  done
  echo "ERROR: server failed to start ($logf)" >&2
  tail -30 "$logf" >&2
  return 1
}

echo "=== 3. HTTP ENGINE API + B=1 SMOKE & STRESS (--max-batch 1) ===" | tee -a "$OUT/summary.log"
start_srv 1 "$OUT/serve_b1.log"
curl -s http://127.0.0.1:8089/v1/engine/info | tee "$OUT/engine_info_b1.json" | head -c 500 | tee -a "$OUT/summary.log"; echo "" | tee -a "$OUT/summary.log"
echo "[POST ane_prefill_enabled=false] $(curl -s -X POST -H 'Content-Type: application/json' -d '{"ane_prefill_enabled":false}' http://127.0.0.1:8089/v1/engine/config | head -c 220)" | tee -a "$OUT/summary.log"
echo "[POST ane_prefill_enabled=true]  $(curl -s -X POST -H 'Content-Type: application/json' -d '{"ane_prefill_enabled":true}' http://127.0.0.1:8089/v1/engine/config | head -c 220)" | tee -a "$OUT/summary.log"
echo "[POST reload_required 409] $(curl -s -o /dev/null -w '%{http_code}' -X POST -H 'Content-Type: application/json' -d '{"kv_bits":4}' http://127.0.0.1:8089/v1/engine/config)" | tee -a "$OUT/summary.log"
echo "[POST bad_param 400]       $(curl -s -o /dev/null -w '%{http_code}' -X POST -H 'Content-Type: application/json' -d '{"bogus":1}' http://127.0.0.1:8089/v1/engine/config)" | tee -a "$OUT/summary.log"

python3 scripts/smoke_prompt.py --url http://127.0.0.1:8089/v1/chat/completions --model "donedynamics/Qwen4-35B-A3B-MLX-4bit" --json-out bench/results/w1_ane_b1_smoke.json | tee -a "$OUT/summary.log"
python3 scripts/stress_probe.py --url http://127.0.0.1:8089/v1/chat/completions --model "donedynamics/Qwen4-35B-A3B-MLX-4bit" --json-out bench/results/w1_ane_b1_stress.json | tee -a "$OUT/summary.log"

echo "=== 4. CONCURRENCY B=1,2,4 (--max-batch 1 vs --max-batch 4) ===" | tee -a "$OUT/summary.log"
python3 - <<'PY' "$OUT/conc_mb1.json" | tee -a "$OUT/summary.log"
import concurrent.futures, json, sys, time, urllib.request
URL = "http://127.0.0.1:8089/v1/chat/completions"
MODEL = "donedynamics/Qwen4-35B-A3B-MLX-4bit"
PROMPTS = [
    "Write a C++20 lock-free SPSC ring buffer with acquire/release atomics and unit test.",
    "Write a Python asyncio rate limiter using token bucket with burst support and tests.",
    "Write a Rust B-tree node split implementation with clear invariants and doc comments.",
    "Write a Metal compute kernel for parallel prefix sum (Blelloch scan) with threadgroup sync.",
]
def one(idx):
    body = json.dumps({"model": MODEL, "temperature": 0.0, "max_tokens": 256,
                       "reasoning_effort": "low", "stream": True,
                       "messages": [{"role": "user", "content": PROMPTS[idx]}]}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); t1 = None; toks = 0; txt = []
    with urllib.request.urlopen(req, timeout=180) as r:
        for raw in r:
            s = raw.decode("utf-8", "replace").strip()
            if not s.startswith("data:") or s == "data: [DONE]": continue
            d = json.loads(s[5:])
            c = d["choices"][0]["delta"]
            piece = c.get("content") or c.get("reasoning_content") or ""
            if piece:
                if t1 is None: t1 = time.perf_counter()
                txt.append(piece)
            if d.get("usage"): toks = d["usage"].get("completion_tokens", toks)
    t2 = time.perf_counter()
    return {"idx": idx, "toks": toks, "ttft_ms": round(((t1 or t2)-t0)*1000, 1),
            "dec_s": round(t2-(t1 or t0), 3), "wall_s": round(t2-t0, 3), "chars": len("".join(txt)), "head": "".join(txt)[:60]}
out = {}
for B in (1, 2, 4):
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=B) as ex:
        res = list(ex.map(one, range(B)))
    wall = time.perf_counter() - t0
    tot = sum(r["toks"] for r in res)
    # decode span from first ttft to last completion
    dec_span = max(r["dec_s"] for r in res)
    out[f"B{B}"] = {"B": B, "wall_s": round(wall, 3), "total_toks": tot,
                    "agg_e2e_tok_s": round(tot/wall, 1), "agg_dec_tok_s": round(tot/dec_span, 1), "streams": res}
    print(f"  [mb1 B={B}] toks={tot} wall={wall:.2f}s agg_e2e={tot/wall:.1f} tok/s agg_dec={tot/dec_span:.1f} tok/s ttft={[r['ttft_ms'] for r in res]}")
json.dump(out, open(sys.argv[1], "w"), indent=2)
PY

start_srv 4 "$OUT/serve_b4.log"
python3 scripts/smoke_prompt.py --url http://127.0.0.1:8089/v1/chat/completions --model "donedynamics/Qwen4-35B-A3B-MLX-4bit" --json-out bench/results/w1_ane_b4_smoke.json | tee -a "$OUT/summary.log"

python3 - <<'PY' "$OUT/conc_mb4.json" | tee -a "$OUT/summary.log"
import concurrent.futures, json, sys, time, urllib.request
URL = "http://127.0.0.1:8089/v1/chat/completions"
MODEL = "donedynamics/Qwen4-35B-A3B-MLX-4bit"
PROMPTS = [
    "Write a C++20 lock-free SPSC ring buffer with acquire/release atomics and unit test.",
    "Write a Python asyncio rate limiter using token bucket with burst support and tests.",
    "Write a Rust B-tree node split implementation with clear invariants and doc comments.",
    "Write a Metal compute kernel for parallel prefix sum (Blelloch scan) with threadgroup sync.",
]
def one(idx):
    body = json.dumps({"model": MODEL, "temperature": 0.0, "max_tokens": 256,
                       "reasoning_effort": "low", "stream": True,
                       "messages": [{"role": "user", "content": PROMPTS[idx]}]}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); t1 = None; toks = 0; txt = []
    with urllib.request.urlopen(req, timeout=180) as r:
        for raw in r:
            s = raw.decode("utf-8", "replace").strip()
            if not s.startswith("data:") or s == "data: [DONE]": continue
            d = json.loads(s[5:])
            c = d["choices"][0]["delta"]
            piece = c.get("content") or c.get("reasoning_content") or ""
            if piece:
                if t1 is None: t1 = time.perf_counter()
                txt.append(piece)
            if d.get("usage"): toks = d["usage"].get("completion_tokens", toks)
    t2 = time.perf_counter()
    return {"idx": idx, "toks": toks, "ttft_ms": round(((t1 or t2)-t0)*1000, 1),
            "dec_s": round(t2-(t1 or t0), 3), "wall_s": round(t2-t0, 3), "chars": len("".join(txt)), "head": "".join(txt)[:60]}
out = {}
for B in (1, 2, 4):
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=B) as ex:
        res = list(ex.map(one, range(B)))
    wall = time.perf_counter() - t0
    tot = sum(r["toks"] for r in res)
    dec_span = max(r["dec_s"] for r in res)
    out[f"B{B}"] = {"B": B, "wall_s": round(wall, 3), "total_toks": tot,
                    "agg_e2e_tok_s": round(tot/wall, 1), "agg_dec_tok_s": round(tot/dec_span, 1), "streams": res}
    print(f"  [mb4 B={B}] toks={tot} wall={wall:.2f}s agg_e2e={tot/wall:.1f} tok/s agg_dec={tot/dec_span:.1f} tok/s ttft={[r['ttft_ms'] for r in res]}")
json.dump(out, open(sys.argv[1], "w"), indent=2)
PY

python3 scripts/bench_concurrency.py --url http://127.0.0.1:8089/v1/chat/completions --model "donedynamics/Qwen4-35B-A3B-MLX-4bit" --json-out bench/results/w1_ane_b4_conc.json | tee -a "$OUT/summary.log"

echo "=== SWAP END ===" | tee -a "$OUT/summary.log"
sysctl -n vm.swapusage | tee -a "$OUT/summary.log"
echo "ANE_BATCH_GATE_DONE" | tee -a "$OUT/summary.log"
