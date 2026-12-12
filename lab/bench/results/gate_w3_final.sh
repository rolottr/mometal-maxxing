#!/usr/bin/env bash
set -euo pipefail
ROOT="/Users/dev/projects/rolottr/qwen4-m4-maxxing"
cd "$ROOT"
OUT="$ROOT/bench/results/w3_final"
mkdir -p "$OUT"
BIN="$ROOT/vendor/mometal/build/mometal"
M32="$ROOT/models/donedynamics-qwen4-mlx-4bit"
MFULL="$ROOT/models/donedynamics-qwen4-mlx-4bit-g64-full"
ANE="$ROOT/models/donedynamics-ane-f16-r256"
DFLASH="$(ls -dt "$HOME/.cache/huggingface/hub/models--incoai--Qwen4-35B-A3B-DFlash2/snapshots/"* | head -n 1)"
COPY_P="$(cat bench/results/roofline/copy_prompt.txt)"

cleanup_lock() {
  rm -f "$ROOT/bench/.gpu_busy"
}
trap cleanup_lock EXIT

echo "bench-gate: w3_final (e266268)" > "$ROOT/bench/.gpu_busy"
pkill -f "mometal serve" 2>/dev/null || true
sleep 2

HEAD_SHA=$(git -C "$ROOT/vendor/mometal" rev-parse --short HEAD)
echo "=== W3 FINAL HEAD=$HEAD_SHA | SWAP START ===" | tee "$OUT/summary.log"
sysctl -n vm.swapusage | tee -a "$OUT/summary.log"

echo "=== 1. CTEST + MTL3 test_qwen4_batch ===" | tee -a "$OUT/summary.log"
ctest --test-dir "$ROOT/vendor/mometal/build" --output-on-failure > "$OUT/ctest.log" 2>&1 || true
grep -E "Passed|Failed|Skipped|tests passed|\[FAIL\]" "$OUT/ctest.log" | tee -a "$OUT/summary.log"
MOMETAL_DISABLE_MTL4_QUEUE=1 "$ROOT/vendor/mometal/build/test_qwen4_batch" > "$OUT/batch_mtl3.log" 2>&1
echo "[test_qwen4_batch MTL3] $(tail -n 2 "$OUT/batch_mtl3.log" | tr '\n' ' ')" | tee -a "$OUT/summary.log"

echo "=== 2. LOSSLESS Q4_g32 (GDN+QSA M=8..32 speedup + Parity + Roofline) ===" | tee -a "$OUT/summary.log"
"$BIN" eval-ppl --model "$M32" --ane-models off --kv-bits 8 --no-dflash --mtp off --tokens-file bench/results/eval_512_tokens.csv --prefix-len 512 --eval-ref bench/results/ref_gpu_512.bin > "$OUT/ppl512.log" 2>&1
echo "  [ppl512 Q4_g32] $(tail -n 1 "$OUT/ppl512.log")" | tee -a "$OUT/summary.log"

"$BIN" run --model "$M32" --no-dflash --mtp off --no-pld --ane-models off --kv-bits 8 --max-tokens 512 --temp 0 --prompt "$COPY_P" > "$OUT/par_m1.txt" 2>/dev/null
MOMETAL_MTL4_FEEDBACK=1 MOMETAL_QWEN4_MTP_TRACE=1 "$BIN" run --model "$M32" --dflash "$DFLASH" --ane-models off --kv-bits 8 --spec-mode copy32 --max-verify-tokens 32 --moe-batched grouped --max-tokens 512 --temp 0 --prompt "$COPY_P" > "$OUT/par_copy32.txt" 2>"$OUT/par_copy32.err"
par=$(diff -q "$OUT/par_m1.txt" "$OUT/par_copy32.txt" >/dev/null && echo "EXACT" || echo "MISMATCH")
echo "  [Q4_g32 Copy32 parity=$par] $(grep '\[stats\]' "$OUT/par_copy32.err")" | tee -a "$OUT/summary.log"

MOMETAL_MTL4_FEEDBACK=1 "$BIN" bench --model "$M32" --no-dflash --mtp off --no-pld --ane-models off --kv-bits 8 --prompt-tokens 512 --gen-tokens 512 > "$OUT/g32_m1.log" 2>&1
echo "  [Q4_g32 M1 raw] $(grep 'Decode:' "$OUT/g32_m1.log")" | tee -a "$OUT/summary.log"

for cfg in \
  "auto_t0|--spec-mode auto" \
  "tree24_t0|--spec-mode tree24" \
  "auto_t07|--spec-mode auto --temp 0.7 --presence-penalty 1.5" \
  "tree24_t07|--spec-mode tree24 --temp 0.7 --presence-penalty 1.5"; do
  IFS='|' read -r tag flags <<< "$cfg"
  MOMETAL_MTL4_FEEDBACK=1 "$BIN" bench --model "$M32" --dflash "$DFLASH" --ane-models off --kv-bits 8 $flags --prompt-tokens 512 --gen-tokens 512 > "$OUT/g32_${tag}.log" 2>&1
  echo "  [Q4_g32 $tag] $(grep 'Decode:' "$OUT/g32_${tag}.log") | $(grep 'Spec:' "$OUT/g32_${tag}.log")" | tee -a "$OUT/summary.log"
done

MOMETAL_MTL4_FEEDBACK=1 MOMETAL_QWEN4_MTP_TRACE=1 "$BIN" run --model "$M32" --dflash "$DFLASH" --ane-models off --kv-bits 8 --spec-mode copy32 --max-verify-tokens 32 --max-tokens 1200 --temp 0 --prompt "$COPY_P" >/dev/null 2>"$OUT/g32_copy32.err"
echo "  [Q4_g32 Copy32 1200t] $(grep '\[stats\]' "$OUT/g32_copy32.err")" | tee -a "$OUT/summary.log"
python3 bench/results/roofline/agg_trace.py "$OUT/g32_copy32.err" | grep -E "^==|M=24|M=32" | tee -a "$OUT/summary.log"

MOMETAL_QWEN4_PROFILE=2 "$BIN" run --model "$M32" --dflash "$DFLASH" --ane-models off --kv-bits 8 --spec-mode auto --max-verify-tokens 16 --max-tokens 400 --temp 0 --prompt "$COPY_P" >/dev/null 2>"$OUT/prof_g32_m16.err"
MOMETAL_QWEN4_PROFILE=2 "$BIN" run --model "$M32" --dflash "$DFLASH" --ane-models off --kv-bits 8 --spec-mode copy32 --max-verify-tokens 32 --max-tokens 400 --temp 0 --prompt "$COPY_P" >/dev/null 2>"$OUT/prof_g32_m32.err"
echo "  [Q4_g32 stage prof M=16 & M=32]" | tee -a "$OUT/summary.log"
python3 bench/results/roofline/agg_prof.py "$OUT/prof_g32_m16.err" "$OUT/prof_g32_m32.err" | grep -E "M= 8|M=16|M=24|M=25|M=32" | tee -a "$OUT/summary.log"

echo "=== 3. g64-full MAX SPEED PRESETS (t288_m16 + gdn_core_m16 + Q4_HEAD + Q3_g64) ===" | tee -a "$OUT/summary.log"
for spec in \
  "g64full_q4_hc4_h4|auto|4|4" \
  "g64full_q3_hc4_h4|3|4|4"; do
  IFS='|' read -r tag moe hc hb <<< "$spec"
  MOMETAL_MTL4_FEEDBACK=1 "$BIN" bench --model "$MFULL" --ane-models off --kv-bits 8 --moe-bits "$moe" --hc-bits "$hc" --head-bits "$hb" --dflash-bits 4 --no-dflash --mtp off --no-pld --prompt-tokens 512 --gen-tokens 512 > "$OUT/${tag}_m1.log" 2>&1
  MOMETAL_MTL4_FEEDBACK=1 "$BIN" bench --model "$MFULL" --ane-models off --kv-bits 8 --moe-bits "$moe" --hc-bits "$hc" --head-bits "$hb" --dflash-bits 4 --dflash "$DFLASH" --prompt-tokens 512 --gen-tokens 512 > "$OUT/${tag}_df.log" 2>&1
  MOMETAL_MTL4_FEEDBACK=1 MOMETAL_QWEN4_MTP_TRACE=1 "$BIN" run --model "$MFULL" --ane-models off --kv-bits 8 --moe-bits "$moe" --hc-bits "$hc" --head-bits "$hb" --dflash-bits 4 --dflash "$DFLASH" --spec-mode copy32 --max-verify-tokens 32 --max-tokens 1200 --temp 0 --prompt "$COPY_P" > "$OUT/${tag}_copy32.txt" 2>"$OUT/${tag}_copy32.err"
  echo "  [$tag M1]     $(grep 'Decode:' "$OUT/${tag}_m1.log")" | tee -a "$OUT/summary.log"
  echo "  [$tag DF]     $(grep 'Decode:' "$OUT/${tag}_df.log") | $(grep 'Spec:' "$OUT/${tag}_df.log")" | tee -a "$OUT/summary.log"
  echo "  [$tag Copy32] $(grep '\[stats\]' "$OUT/${tag}_copy32.err")" | tee -a "$OUT/summary.log"
  python3 bench/results/roofline/agg_trace.py "$OUT/${tag}_copy32.err" | grep -E "M=32" | tee -a "$OUT/summary.log"
done

MOMETAL_QWEN4_PROFILE=2 "$BIN" run --model "$MFULL" --dflash "$DFLASH" --ane-models off --kv-bits 8 --hc-bits 4 --head-bits 4 --dflash-bits 4 --spec-mode copy32 --max-verify-tokens 32 --max-tokens 400 --temp 0 --prompt "$COPY_P" >/dev/null 2>"$OUT/prof_g64full_m32.err"
echo "  [g64full_q4_hc4_h4 stage prof M=32]" | tee -a "$OUT/summary.log"
python3 bench/results/roofline/agg_prof.py "$OUT/prof_g64full_m32.err" | grep -E "M=24|M=25|M=32" | tee -a "$OUT/summary.log"

echo "=== 4. LIVE :8089 SERVER + SMOKE + STRESS + B=2/B=4 ===" | tee -a "$OUT/summary.log"
nohup "$BIN" serve --model "$M32" --dflash "$DFLASH" --ane-models "$ANE" --ane-prefill on --kv-bits 8 --max-batch 4 --model-name "donedynamics/Qwen4-35B-A3B-MLX-4bit" --host 127.0.0.1 --port 8089 > "$OUT/serve_8089.log" 2>&1 &
for i in $(seq 1 80); do
  if curl -s -m 2 http://127.0.0.1:8089/v1/engine/info >/dev/null 2>&1; then break; fi
  sleep 0.5
done
python3 scripts/smoke_prompt.py --url http://127.0.0.1:8089/v1/chat/completions --model "donedynamics/Qwen4-35B-A3B-MLX-4bit" --json-out bench/results/w3_final_smoke.json | tee -a "$OUT/summary.log"
python3 scripts/stress_probe.py --url http://127.0.0.1:8089/v1/chat/completions --model "donedynamics/Qwen4-35B-A3B-MLX-4bit" --json-out bench/results/w3_final_stress.json | tee -a "$OUT/summary.log"
python3 - <<'PY' | tee -a "$OUT/summary.log"
import concurrent.futures, json, time, urllib.request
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
    t0 = time.perf_counter(); t1 = None; toks = 0
    with urllib.request.urlopen(req, timeout=180) as r:
        for raw in r:
            s = raw.decode("utf-8", "replace").strip()
            if not s.startswith("data:") or s == "data: [DONE]": continue
            d = json.loads(s[5:])
            ch = d.get("choices") or []
            if ch and ((ch[0].get("delta") or {}).get("content") or (ch[0].get("delta") or {}).get("reasoning_content")):
                if t1 is None: t1 = time.perf_counter()
            if d.get("usage"): toks = d["usage"].get("completion_tokens", toks)
    t2 = time.perf_counter()
    return {"toks": toks, "ttft_ms": round(((t1 or t2)-t0)*1000, 1), "dec_s": round(t2-(t1 or t0), 3)}
for mode, temp, pp in (("T0", 0.0, 0.0), ("T07_pp15", 0.7, 1.5)):
    for B in (2, 4):
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=B) as ex:
            res = list(ex.map(lambda i: one(i, temp, pp), range(B)))
        wall = time.perf_counter() - t0
        tot = sum(r["toks"] for r in res); dec_span = max(r["dec_s"] for r in res)
        print(f"  [B-spec {mode}_B{B}] toks={tot:4d} wall={wall:.2f}s agg_e2e={tot/wall:5.1f} tok/s agg_dec={tot/dec_span:5.1f} tok/s ttft={[r['ttft_ms'] for r in res]}")
PY

echo "=== SWAP END ===" | tee -a "$OUT/summary.log"
sysctl -n vm.swapusage | tee -a "$OUT/summary.log"
echo "W3_FINAL_GATE_DONE" | tee -a "$OUT/summary.log"
