#!/usr/bin/env bash
set -euo pipefail
ROOT="/Users/dev/projects/rolottr/qwen4-m4-maxxing"
cd "$ROOT"
OUT="$ROOT/bench/results/w3_unified"
mkdir -p "$OUT"
BIN="$ROOT/vendor/mometal/build/mometal"
M32="$ROOT/models/donedynamics-qwen4-mlx-4bit"
M64="$ROOT/models/donedynamics-qwen4-mlx-4bit-g64-cal"
MFULL="$ROOT/models/donedynamics-qwen4-mlx-4bit-g64-full"
ANE="$ROOT/models/donedynamics-ane-f16-r256"
DFLASH="$(ls -dt "$HOME/.cache/huggingface/hub/models--incoai--Qwen4-35B-A3B-DFlash2/snapshots/"* | head -n 1)"
COPY_P="$(cat bench/results/roofline/copy_prompt.txt)"

cleanup_lock() {
  rm -f "$ROOT/bench/.gpu_busy"
}
trap cleanup_lock EXIT

echo "bench-gate: w3_unified (quant-5025504 + metal-moe-c7a774c)" > "$ROOT/bench/.gpu_busy"
pkill -f "mometal serve" 2>/dev/null || true
sleep 2

HEAD_SHA=$(git -C "$ROOT/vendor/mometal" rev-parse --short HEAD)
echo "=== W3 UNIFIED HEAD=$HEAD_SHA | SWAP START ===" | tee "$OUT/summary.log"
sysctl -n vm.swapusage | tee -a "$OUT/summary.log"

echo "=== 1. CTEST + MTL3 test_qwen4_batch (9/9) ===" | tee -a "$OUT/summary.log"
ctest --test-dir "$ROOT/vendor/mometal/build" --output-on-failure > "$OUT/ctest.log" 2>&1 || true
grep -E "Passed|Failed|Skipped|tests passed|\[FAIL\]" "$OUT/ctest.log" | tee -a "$OUT/summary.log"
MOMETAL_DISABLE_MTL4_QUEUE=1 "$ROOT/vendor/mometal/build/test_qwen4_batch" > "$OUT/batch_mtl3.log" 2>&1
echo "[test_qwen4_batch MTL3] $(tail -n 2 "$OUT/batch_mtl3.log" | tr '\n' ' ')" | tee -a "$OUT/summary.log"

echo "=== 2. METAL-MOE kDecodeRows=32 PARITY & A/B (grouped vs per-slot, mtl4 vs mtl3, M=1/16/24/32) ===" | tee -a "$OUT/summary.log"
"$BIN" eval-ppl --model "$M32" --ane-models off --kv-bits 8 --no-dflash --mtp off --tokens-file bench/results/eval_512_tokens.csv --prefix-len 512 --eval-ref bench/results/ref_gpu_512.bin > "$OUT/ppl512_base.log" 2>&1
echo "  [ppl512 Q4_g32] $(tail -n 1 "$OUT/ppl512_base.log")" | tee -a "$OUT/summary.log"

# M=1 raw: mtl4 vs mtl3
MOMETAL_MTL4_FEEDBACK=1 "$BIN" bench --model "$M32" --no-dflash --mtp off --no-pld --ane-models off --kv-bits 8 --metal-runner mtl4 --prompt-tokens 512 --gen-tokens 512 > "$OUT/m1_mtl4.log" 2>&1
MOMETAL_MTL4_FEEDBACK=1 "$BIN" bench --model "$M32" --no-dflash --mtp off --no-pld --ane-models off --kv-bits 8 --metal-runner mtl3 --prompt-tokens 512 --gen-tokens 512 > "$OUT/m1_mtl3.log" 2>&1
echo "  [M1 mtl4] $(grep 'Decode:' "$OUT/m1_mtl4.log")" | tee -a "$OUT/summary.log"
echo "  [M1 mtl3] $(grep 'Decode:' "$OUT/m1_mtl3.log")" | tee -a "$OUT/summary.log"

# Copy-32 greedy parity + grouped vs per-slot + mtl4 vs mtl3
"$BIN" run --model "$M32" --no-dflash --mtp off --no-pld --ane-models off --kv-bits 8 --max-tokens 512 --temp 0 --prompt "$COPY_P" > "$OUT/par_copy_m1.txt" 2>/dev/null
for cfg in "grp_m4|--moe-batched grouped --metal-runner mtl4" "ps_m4|--moe-batched per-slot --metal-runner mtl4" "grp_m3|--moe-batched grouped --metal-runner mtl3"; do
  IFS='|' read -r tag flags <<< "$cfg"
  MOMETAL_MTL4_FEEDBACK=1 MOMETAL_QWEN4_MTP_TRACE=1 "$BIN" run --model "$M32" --dflash "$DFLASH" --ane-models off --kv-bits 8 --spec-mode copy32 --max-verify-tokens 32 $flags --max-tokens 512 --temp 0 --prompt "$COPY_P" > "$OUT/par_copy32_${tag}.txt" 2>"$OUT/par_copy32_${tag}.err"
  par=$(diff -q "$OUT/par_copy_m1.txt" "$OUT/par_copy32_${tag}.txt" >/dev/null && echo "EXACT" || echo "MISMATCH")
  echo "  [Copy32 $tag] parity=$par | $(grep '\[stats\]' "$OUT/par_copy32_${tag}.err")" | tee -a "$OUT/summary.log"
done

# Full 1200-tok Copy-32 (grouped vs per-slot vs M=16) + Tree-24 / Auto (T=0 & T=0.7 pp=1.5)
for cfg in \
  "copy16_grp|--spec-mode auto --max-verify-tokens 16 --moe-batched grouped" \
  "copy32_grp|--spec-mode copy32 --max-verify-tokens 32 --moe-batched grouped" \
  "copy32_ps|--spec-mode copy32 --max-verify-tokens 32 --moe-batched per-slot" \
  "copy32_auto|--spec-mode auto --max-verify-tokens 32 --moe-batched grouped"; do
  IFS='|' read -r tag flags <<< "$cfg"
  MOMETAL_MTL4_FEEDBACK=1 MOMETAL_QWEN4_MTP_TRACE=1 "$BIN" run --model "$M32" --dflash "$DFLASH" --ane-models off --kv-bits 8 $flags --max-tokens 1200 --temp 0 --prompt "$COPY_P" >/dev/null 2>"$OUT/${tag}.err"
  echo "  [$tag] $(grep '\[stats\]' "$OUT/${tag}.err")" | tee -a "$OUT/summary.log"
done
python3 bench/results/roofline/agg_trace.py "$OUT/copy16_grp.err" "$OUT/copy32_grp.err" "$OUT/copy32_ps.err" | grep -E "^==|M=16|M=24|M=32" | tee -a "$OUT/summary.log"

for cfg in \
  "t0_auto_grp|--spec-mode auto --moe-batched grouped" \
  "t0_tree24_grp|--spec-mode tree24 --moe-batched grouped" \
  "t0_tree24_ps|--spec-mode tree24 --moe-batched per-slot" \
  "t07_auto_grp|--spec-mode auto --moe-batched grouped --temp 0.7 --presence-penalty 1.5" \
  "t07_tree24_grp|--spec-mode tree24 --moe-batched grouped --temp 0.7 --presence-penalty 1.5"; do
  IFS='|' read -r tag flags <<< "$cfg"
  MOMETAL_MTL4_FEEDBACK=1 "$BIN" bench --model "$M32" --dflash "$DFLASH" --ane-models off --kv-bits 8 $flags --prompt-tokens 512 --gen-tokens 512 > "$OUT/bench_${tag}.log" 2>&1
  echo "  [bench $tag] $(grep 'Decode:' "$OUT/bench_${tag}.log") | $(grep 'Spec:' "$OUT/bench_${tag}.log")" | tee -a "$OUT/summary.log"
done

# Stage profile at M=16, M=24, M=32 (grouped)
MOMETAL_QWEN4_PROFILE=2 "$BIN" run --model "$M32" --dflash "$DFLASH" --ane-models off --kv-bits 8 --spec-mode copy32 --max-verify-tokens 32 --moe-batched grouped --max-tokens 400 --temp 0 --prompt "$COPY_P" >/dev/null 2>"$OUT/prof_m32_grp.err"
MOMETAL_QWEN4_PROFILE=2 "$BIN" run --model "$M32" --dflash "$DFLASH" --ane-models off --kv-bits 8 --spec-mode auto --max-verify-tokens 16 --moe-batched grouped --max-tokens 400 --temp 0 --prompt "$COPY_P" >/dev/null 2>"$OUT/prof_m16_grp.err"
echo "  [stage prof M16 & M32 grouped]" | tee -a "$OUT/summary.log"
python3 bench/results/roofline/agg_prof.py "$OUT/prof_m16_grp.err" "$OUT/prof_m32_grp.err" | tee -a "$OUT/summary.log"

echo "=== 3. QUANT WAVE 3 (Q4_HEAD 160B SB + Q4_g64-full + Copy-32) ===" | tee -a "$OUT/summary.log"
run_q() {
  local tag="$1" mod="$2" hc="$3" moe="$4" hb="$5" dfb="$6"
  echo "--- PRESET: $tag (hc=$hc moe=$moe head=$hb df=$dfb) ---" | tee -a "$OUT/summary.log"
  "$BIN" eval-ppl --model "$mod" --ane-models off --kv-bits 8 --hc-bits "$hc" --moe-bits "$moe" --head-bits "$hb" --dflash-bits "$dfb" \
    --no-dflash --mtp off --tokens-file bench/results/eval_512_tokens.csv --prefix-len 512 \
    --eval-ref bench/results/ref_gpu_512.bin > "$OUT/${tag}_ppl512.log" 2>&1
  echo "  [ppl512] $(tail -n 1 "$OUT/${tag}_ppl512.log")" | tee -a "$OUT/summary.log"
  "$BIN" eval-ppl --model "$mod" --ane-models off --kv-bits 8 --hc-bits "$hc" --moe-bits "$moe" --head-bits "$hb" --dflash-bits "$dfb" \
    --no-dflash --mtp off --tokens-file bench/results/eval_16k_tokens.csv --prefix-len 16384 \
    --eval-ref bench/results/ref_gpu_16k.bin > "$OUT/${tag}_ppl16k.log" 2>&1
  echo "  [ppl16k] $(tail -n 1 "$OUT/${tag}_ppl16k.log")" | tee -a "$OUT/summary.log"
  MOMETAL_MTL4_FEEDBACK=1 "$BIN" bench --model "$mod" --ane-models off --kv-bits 8 --hc-bits "$hc" --moe-bits "$moe" --head-bits "$hb" --dflash-bits "$dfb" \
    --no-dflash --mtp off --no-pld --prompt-tokens 512 --gen-tokens 512 > "$OUT/${tag}_m1.log" 2>&1
  echo "  [M1]     $(grep 'Decode:' "$OUT/${tag}_m1.log")" | tee -a "$OUT/summary.log"
  MOMETAL_MTL4_FEEDBACK=1 "$BIN" bench --model "$mod" --ane-models off --kv-bits 8 --hc-bits "$hc" --moe-bits "$moe" --head-bits "$hb" --dflash-bits "$dfb" \
    --dflash "$DFLASH" --prompt-tokens 512 --gen-tokens 512 > "$OUT/${tag}_df.log" 2>&1
  echo "  [DF]     $(grep 'Decode:' "$OUT/${tag}_df.log") | $(grep 'Spec:' "$OUT/${tag}_df.log")" | tee -a "$OUT/summary.log"
  MOMETAL_MTL4_FEEDBACK=1 "$BIN" run --model "$mod" --ane-models off --kv-bits 8 --hc-bits "$hc" --moe-bits "$moe" --head-bits "$hb" --dflash-bits "$dfb" \
    --dflash "$DFLASH" --spec-mode copy32 --max-verify-tokens 32 --max-tokens 1200 --temp 0 --prompt "$COPY_P" >/dev/null 2>"$OUT/${tag}_copy32.err"
  echo "  [Copy32] $(grep '\[stats\]' "$OUT/${tag}_copy32.err")" | tee -a "$OUT/summary.log"
}

run_q "g64cal_hc4_h4_df4"     "$M64"   4 auto 4 4
run_q "g64full_hc8_h8_df4"    "$MFULL" 8 auto 8 4
run_q "g64full_hc6_h6_df4"    "$MFULL" 6 auto 6 4
run_q "g64full_hc4_h4_df4"    "$MFULL" 4 auto 4 4
run_q "g64full_q3_hc4_h4_df4" "$MFULL" 4 3    4 4

echo "=== 4. LIVE :8089 SERVER + B=4 x 8 BATCHED SPEC BURST ===" | tee -a "$OUT/summary.log"
nohup "$BIN" serve --model "$M32" --dflash "$DFLASH" --ane-models "$ANE" --ane-prefill on --kv-bits 8 --max-batch 4 --model-name "donedynamics/Qwen4-35B-A3B-MLX-4bit" --host 127.0.0.1 --port 8089 > "$OUT/serve_8089.log" 2>&1 &
for i in $(seq 1 80); do
  if curl -s -m 2 http://127.0.0.1:8089/v1/engine/info >/dev/null 2>&1; then break; fi
  sleep 0.5
done
curl -s http://127.0.0.1:8089/v1/engine/info | tee "$OUT/engine_info.json" | head -c 500 | tee -a "$OUT/summary.log"; echo "" | tee -a "$OUT/summary.log"
python3 scripts/smoke_prompt.py --url http://127.0.0.1:8089/v1/chat/completions --model "donedynamics/Qwen4-35B-A3B-MLX-4bit" --json-out bench/results/w3_unified_smoke.json | tee -a "$OUT/summary.log"

python3 - <<'PY' "$OUT/conc_b4_m32.json" | tee -a "$OUT/summary.log"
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
    return {"idx": idx, "toks": toks, "ttft_ms": round(((t1 or t2)-t0)*1000, 1), "dec_s": round(t2-(t1 or t0), 3), "wall_s": round(t2-t0, 3)}
out = {}
for mode, temp, pp in (("T0", 0.0, 0.0), ("T07_pp15", 0.7, 1.5)):
    for B in (2, 4):
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=B) as ex:
            res = list(ex.map(lambda i: one(i, temp, pp), range(B)))
        wall = time.perf_counter() - t0
        tot = sum(r["toks"] for r in res); dec_span = max(r["dec_s"] for r in res)
        key = f"{mode}_B{B}"
        out[key] = {"wall_s": round(wall, 3), "toks": tot, "agg_e2e": round(tot/wall, 1), "agg_dec": round(tot/dec_span, 1), "ttft": [r["ttft_ms"] for r in res]}
        print(f"  [B-spec-M32 {key:11s}] toks={tot:4d} wall={wall:.2f}s agg_e2e={tot/wall:5.1f} tok/s agg_dec={tot/dec_span:5.1f} tok/s ttft={[r['ttft_ms'] for r in res]}")
json.dump(out, open(sys.argv[1], "w"), indent=2)
PY

echo "=== SWAP END ===" | tee -a "$OUT/summary.log"
sysctl -n vm.swapusage | tee -a "$OUT/summary.log"
echo "W3_UNIFIED_GATE_DONE" | tee -a "$OUT/summary.log"
