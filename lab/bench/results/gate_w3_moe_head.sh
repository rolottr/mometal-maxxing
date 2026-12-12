#!/usr/bin/env bash
set -euo pipefail
ROOT="/Users/dev/projects/rolottr/qwen4-m4-maxxing"
cd "$ROOT"
OUT="$ROOT/bench/results/w3_moe_head"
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

echo "bench-gate: w3_moe_head (4cc833b)" > "$ROOT/bench/.gpu_busy"
pkill -f "mometal serve" 2>/dev/null || true
sleep 2

HEAD_SHA=$(git -C "$ROOT/vendor/mometal" rev-parse --short HEAD)
echo "=== W3 MOE+HEAD HEAD=$HEAD_SHA | SWAP START ===" | tee "$OUT/summary.log"
sysctl -n vm.swapusage | tee -a "$OUT/summary.log"

echo "=== 1. TARGETED TESTS ===" | tee -a "$OUT/summary.log"
for t in test_quant_max test_tfc_shaders test_qwen4_tree test_qwen4_batch test_e2e_synthetic; do
  "$ROOT/vendor/mometal/build/$t" > "$OUT/${t}.log" 2>&1
  echo "  [$t] $(tail -n 2 "$OUT/${t}.log" | tr '\n' ' ')" | tee -a "$OUT/summary.log"
done

echo "=== 2. LOSSLESS Q4_g32 (Q8_head M=32 fix + Copy32 + Tree24) ===" | tee -a "$OUT/summary.log"
"$BIN" run --model "$M32" --no-dflash --mtp off --no-pld --ane-models off --kv-bits 8 --max-tokens 512 --temp 0 --prompt "$COPY_P" > "$OUT/par_g32_m1.txt" 2>/dev/null
MOMETAL_MTL4_FEEDBACK=1 MOMETAL_QWEN4_MTP_TRACE=1 "$BIN" run --model "$M32" --dflash "$DFLASH" --ane-models off --kv-bits 8 --spec-mode copy32 --max-verify-tokens 32 --moe-batched grouped --max-tokens 512 --temp 0 --prompt "$COPY_P" > "$OUT/par_g32_grp.txt" 2>"$OUT/par_g32_grp.err"
par=$(diff -q "$OUT/par_g32_m1.txt" "$OUT/par_g32_grp.txt" >/dev/null && echo "EXACT" || echo "MISMATCH")
echo "  [Q4_g32 Copy32 parity=$par] $(grep '\[stats\]' "$OUT/par_g32_grp.err")" | tee -a "$OUT/summary.log"

MOMETAL_MTL4_FEEDBACK=1 MOMETAL_QWEN4_MTP_TRACE=1 "$BIN" run --model "$M32" --dflash "$DFLASH" --ane-models off --kv-bits 8 --spec-mode copy32 --max-verify-tokens 32 --moe-batched grouped --max-tokens 1200 --temp 0 --prompt "$COPY_P" >/dev/null 2>"$OUT/g32_copy32_grp.err"
echo "  [Q4_g32 Copy32 1200t grp] $(grep '\[stats\]' "$OUT/g32_copy32_grp.err")" | tee -a "$OUT/summary.log"
python3 bench/results/roofline/agg_trace.py "$OUT/g32_copy32_grp.err" | grep -E "^==|M=24|M=32" | tee -a "$OUT/summary.log"

MOMETAL_MTL4_FEEDBACK=1 "$BIN" bench --model "$M32" --dflash "$DFLASH" --ane-models off --kv-bits 8 --spec-mode tree24 --moe-batched grouped --prompt-tokens 512 --gen-tokens 512 > "$OUT/g32_tree24_t0.log" 2>&1
MOMETAL_MTL4_FEEDBACK=1 "$BIN" bench --model "$M32" --dflash "$DFLASH" --ane-models off --kv-bits 8 --spec-mode tree24 --moe-batched grouped --temp 0.7 --presence-penalty 1.5 --prompt-tokens 512 --gen-tokens 512 > "$OUT/g32_tree24_t07.log" 2>&1
echo "  [Q4_g32 Tree24 T=0]   $(grep 'Decode:' "$OUT/g32_tree24_t0.log") | $(grep 'Spec:' "$OUT/g32_tree24_t0.log")" | tee -a "$OUT/summary.log"
echo "  [Q4_g32 Tree24 T=0.7] $(grep 'Decode:' "$OUT/g32_tree24_t07.log") | $(grep 'Spec:' "$OUT/g32_tree24_t07.log")" | tee -a "$OUT/summary.log"

MOMETAL_QWEN4_PROFILE=2 "$BIN" run --model "$M32" --dflash "$DFLASH" --ane-models off --kv-bits 8 --spec-mode copy32 --max-verify-tokens 32 --moe-batched grouped --max-tokens 400 --temp 0 --prompt "$COPY_P" >/dev/null 2>"$OUT/prof_g32_m32.err"
echo "  [Q4_g32 stage prof M=32]" | tee -a "$OUT/summary.log"
python3 bench/results/roofline/agg_prof.py "$OUT/prof_g32_m32.err" | grep -E "M= 8|M=24|M=25|M=32" | tee -a "$OUT/summary.log"

echo "=== 3. g64-full + Q3_g64 GROUPED MoE AT M=17..32 ===" | tee -a "$OUT/summary.log"
for mb in grouped per-slot; do
  MOMETAL_MTL4_FEEDBACK=1 MOMETAL_QWEN4_MTP_TRACE=1 "$BIN" run --model "$MFULL" --dflash "$DFLASH" --ane-models off --kv-bits 8 --moe-bits 3 --hc-bits 4 --head-bits 4 --dflash-bits 4 --spec-mode copy32 --max-verify-tokens 32 --moe-batched "$mb" --max-tokens 1200 --temp 0 --prompt "$COPY_P" > "$OUT/q3_copy32_${mb}.txt" 2>"$OUT/q3_copy32_${mb}.err"
  echo "  [g64full_q3_hc4_h4 Copy32 $mb] $(grep '\[stats\]' "$OUT/q3_copy32_${mb}.err")" | tee -a "$OUT/summary.log"
done
par_q3=$(diff -q "$OUT/q3_copy32_grouped.txt" "$OUT/q3_copy32_per-slot.txt" >/dev/null && echo "EXACT" || echo "DIFF")
echo "  [Q3 Copy32 grouped vs per-slot parity: $par_q3]" | tee -a "$OUT/summary.log"

MOMETAL_MTL4_FEEDBACK=1 MOMETAL_QWEN4_MTP_TRACE=1 "$BIN" run --model "$MFULL" --dflash "$DFLASH" --ane-models off --kv-bits 8 --hc-bits 4 --head-bits 4 --dflash-bits 4 --spec-mode copy32 --max-verify-tokens 32 --moe-batched grouped --max-tokens 1200 --temp 0 --prompt "$COPY_P" >/dev/null 2>"$OUT/g64full_copy32_grp.err"
echo "  [g64full_q4_hc4_h4 Copy32 grp] $(grep '\[stats\]' "$OUT/g64full_copy32_grp.err")" | tee -a "$OUT/summary.log"
python3 bench/results/roofline/agg_trace.py "$OUT/q3_copy32_grouped.err" "$OUT/q3_copy32_per-slot.err" "$OUT/g64full_copy32_grp.err" | grep -E "^==|M=32" | tee -a "$OUT/summary.log"

MOMETAL_QWEN4_PROFILE=2 "$BIN" run --model "$MFULL" --dflash "$DFLASH" --ane-models off --kv-bits 8 --moe-bits 3 --hc-bits 4 --head-bits 4 --dflash-bits 4 --spec-mode copy32 --max-verify-tokens 32 --moe-batched grouped --max-tokens 400 --temp 0 --prompt "$COPY_P" >/dev/null 2>"$OUT/prof_q3_m32.err"
echo "  [g64full_q3_hc4_h4 stage prof M=32]" | tee -a "$OUT/summary.log"
python3 bench/results/roofline/agg_prof.py "$OUT/prof_q3_m32.err" | grep -E "M= 8|M=24|M=25|M=32" | tee -a "$OUT/summary.log"

echo "=== 4. LIVE :8089 SERVER + B=2/B=4 BATCHED SPEC ===" | tee -a "$OUT/summary.log"
nohup "$BIN" serve --model "$M32" --dflash "$DFLASH" --ane-models "$ANE" --ane-prefill on --kv-bits 8 --max-batch 4 --model-name "donedynamics/Qwen4-35B-A3B-MLX-4bit" --host 127.0.0.1 --port 8089 > "$OUT/serve_8089.log" 2>&1 &
for i in $(seq 1 80); do
  if curl -s -m 2 http://127.0.0.1:8089/v1/engine/info >/dev/null 2>&1; then break; fi
  sleep 0.5
done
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
echo "W3_MOE_HEAD_DONE" | tee -a "$OUT/summary.log"
