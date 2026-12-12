#!/usr/bin/env bash
set -euo pipefail
ROOT="/Users/dev/projects/rolottr/qwen4-m4-maxxing"
cd "$ROOT"
OUT="$ROOT/bench/results/w2_unified"
mkdir -p "$OUT"
BIN="$ROOT/vendor/mometal/build/mometal"
M32="$ROOT/models/donedynamics-qwen4-mlx-4bit"
M64="$ROOT/models/donedynamics-qwen4-mlx-4bit-g64-cal"
ANE="$ROOT/models/donedynamics-ane-f16-r256"
DFLASH="$(ls -dt "$HOME/.cache/huggingface/hub/models--incoai--Qwen4-35B-A3B-DFlash2/snapshots/"* | head -n 1)"
COPY_P="$(cat bench/results/roofline/copy_prompt.txt)"

cleanup_lock() {
  rm -f "$ROOT/bench/.gpu_busy"
}
trap cleanup_lock EXIT

echo "bench-gate: w2_unified" > "$ROOT/bench/.gpu_busy"
pkill -f "mometal serve" 2>/dev/null || true
sleep 2

HEAD_SHA=$(git -C "$ROOT/vendor/mometal" rev-parse --short HEAD)
echo "=== UNIFIED HEAD=$HEAD_SHA | SWAP START ===" | tee "$OUT/summary.log"
sysctl -n vm.swapusage | tee -a "$OUT/summary.log"

echo "=== 1. CTEST ===" | tee -a "$OUT/summary.log"
ctest --test-dir "$ROOT/vendor/mometal/build" --output-on-failure > "$OUT/ctest.log" 2>&1 || true
grep -E "Passed|Failed|Skipped|tests passed|\[FAIL\]" "$OUT/ctest.log" | tee -a "$OUT/summary.log"

echo "=== 2. QUANT W2 FIX VERIFICATION (--dflash-bits 4 BitScreen + g64_hc6_h6 + q3_hc6_h6) ===" | tee -a "$OUT/summary.log"
"$BIN" eval-ppl --model "$M32" --ane-models off --kv-bits 8 --hc-bits 8 --head-bits 8 --dflash-bits 4 \
  --no-dflash --mtp off --tokens-file bench/results/eval_512_tokens.csv --prefix-len 512 \
  --eval-ref bench/results/ref_gpu_512.bin > "$OUT/ppl512_h8_df4.log" 2>&1
echo "  [ppl512 h8 df4] $(tail -n 1 "$OUT/ppl512_h8_df4.log")" | tee -a "$OUT/summary.log"

for dfb in auto 4; do
  MOMETAL_MTL4_FEEDBACK=1 MOMETAL_QWEN4_MTP_TRACE=1 "$BIN" bench --model "$M32" --dflash "$DFLASH" --ane-models off --kv-bits 8 --hc-bits 8 --head-bits 8 --dflash-bits "$dfb" --prompt-tokens 512 --gen-tokens 512 > "$OUT/g32_t0_df${dfb}.log" 2>&1
  echo "  [g32 T=0 df=$dfb]   $(grep 'Decode:' "$OUT/g32_t0_df${dfb}.log") | $(grep 'Spec:' "$OUT/g32_t0_df${dfb}.log")" | tee -a "$OUT/summary.log"
  grep "DFlash 2 draft head:" "$OUT/g32_t0_df${dfb}.log" | tee -a "$OUT/summary.log"
  MOMETAL_MTL4_FEEDBACK=1 "$BIN" bench --model "$M32" --dflash "$DFLASH" --ane-models off --kv-bits 8 --hc-bits 8 --head-bits 8 --dflash-bits "$dfb" --temp 0.7 --presence-penalty 1.5 --prompt-tokens 512 --gen-tokens 512 > "$OUT/g32_t07_df${dfb}.log" 2>&1
  echo "  [g32 T=0.7 df=$dfb] $(grep 'Decode:' "$OUT/g32_t07_df${dfb}.log") | $(grep 'Spec:' "$OUT/g32_t07_df${dfb}.log")" | tee -a "$OUT/summary.log"
done
python3 bench/results/roofline/agg_trace.py "$OUT/g32_t0_dfauto.log" "$OUT/g32_t0_df4.log" | grep -E "^==|M= 4|M= 8" | tee -a "$OUT/summary.log"

for spec in "g64_hc6_h6_df4|$M64|6|auto|6|4" "q3_hc6_h6_df4|$M32|6|3|6|4"; do
  IFS='|' read -r tag mod hc moe hb dfb <<< "$spec"
  MOMETAL_MTL4_FEEDBACK=1 "$BIN" bench --model "$mod" --ane-models off --kv-bits 8 --hc-bits "$hc" --moe-bits "$moe" --head-bits "$hb" --dflash-bits "$dfb" --no-dflash --mtp off --no-pld --prompt-tokens 512 --gen-tokens 512 > "$OUT/${tag}_m1.log" 2>&1
  MOMETAL_MTL4_FEEDBACK=1 "$BIN" bench --model "$mod" --ane-models off --kv-bits 8 --hc-bits "$hc" --moe-bits "$moe" --head-bits "$hb" --dflash-bits "$dfb" --dflash "$DFLASH" --prompt-tokens 512 --gen-tokens 512 > "$OUT/${tag}_df.log" 2>&1
  MOMETAL_MTL4_FEEDBACK=1 "$BIN" run --model "$mod" --ane-models off --kv-bits 8 --hc-bits "$hc" --moe-bits "$moe" --head-bits "$hb" --dflash-bits "$dfb" --dflash "$DFLASH" --max-tokens 1200 --temp 0 --prompt "$COPY_P" > /dev/null 2>"$OUT/${tag}_copy.err"
  echo "  [$tag M1]     $(grep 'Decode:' "$OUT/${tag}_m1.log")" | tee -a "$OUT/summary.log"
  echo "  [$tag DF]     $(grep 'Decode:' "$OUT/${tag}_df.log") | $(grep 'Spec:' "$OUT/${tag}_df.log")" | tee -a "$OUT/summary.log"
  echo "  [$tag Copy16] $(grep '\[stats\]' "$OUT/${tag}_copy.err")" | tee -a "$OUT/summary.log"
done

echo "=== 3. START LIVE :8089 UNIFIED SERVER + SMOKE + STRESS + B=4 ===" | tee -a "$OUT/summary.log"
nohup "$BIN" serve --model "$M32" --dflash "$DFLASH" --ane-models "$ANE" --ane-prefill on --kv-bits 8 --max-batch 4 --model-name "donedynamics/Qwen4-35B-A3B-MLX-4bit" --host 127.0.0.1 --port 8089 > "$OUT/serve_8089.log" 2>&1 &
for i in $(seq 1 80); do
  if curl -s -m 2 http://127.0.0.1:8089/v1/engine/info >/dev/null 2>&1; then break; fi
  sleep 0.5
done
curl -s http://127.0.0.1:8089/v1/engine/info | tee "$OUT/engine_info.json" | head -c 600 | tee -a "$OUT/summary.log"; echo "" | tee -a "$OUT/summary.log"

python3 scripts/smoke_prompt.py --url http://127.0.0.1:8089/v1/chat/completions --model "donedynamics/Qwen4-35B-A3B-MLX-4bit" --json-out bench/results/w2_unified_smoke.json | tee -a "$OUT/summary.log"
python3 scripts/stress_probe.py --url http://127.0.0.1:8089/v1/chat/completions --model "donedynamics/Qwen4-35B-A3B-MLX-4bit" --json-out bench/results/w2_unified_stress.json | tee -a "$OUT/summary.log"
grep "\[req\]" "$OUT/serve_8089.log" | tail -16 | tee -a "$OUT/summary.log"

echo "=== SWAP END ===" | tee -a "$OUT/summary.log"
sysctl -n vm.swapusage | tee -a "$OUT/summary.log"
echo "W2_UNIFIED_GATE_DONE" | tee -a "$OUT/summary.log"
