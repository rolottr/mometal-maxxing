#!/usr/bin/env bash
set -euo pipefail
ROOT="/Users/dev/projects/rolottr/qwen4-m4-maxxing"
cd "$ROOT"
OUT="$ROOT/bench/results/w1_quant"
mkdir -p "$OUT"
BIN="$ROOT/vendor/mometal/build/mometal"
M32="$ROOT/models/donedynamics-qwen4-mlx-4bit"
M64="$ROOT/models/donedynamics-qwen4-mlx-4bit-g64-cal"
DFLASH="$(ls -dt "$HOME/.cache/huggingface/hub/models--incoai--Qwen4-35B-A3B-DFlash2/snapshots/"* | head -n 1)"
COPY_P="$(cat bench/results/roofline/copy_prompt.txt)"

cleanup_lock() {
  rm -f "$ROOT/bench/.gpu_busy"
}
trap cleanup_lock EXIT

echo "bench-gate: w1_quant (514a264)" > "$ROOT/bench/.gpu_busy"
pkill -f "mometal serve" 2>/dev/null || true
sleep 2

echo "=== SWAP START ===" | tee "$OUT/summary.log"
sysctl -n vm.swapusage | tee -a "$OUT/summary.log"

echo "=== 1. CTEST ===" | tee -a "$OUT/summary.log"
ctest --test-dir "$ROOT/vendor/mometal/build" --output-on-failure > "$OUT/ctest.log" 2>&1 || true
grep -E "Passed|Failed|Skipped|tests passed|\[FAIL\]" "$OUT/ctest.log" | tee -a "$OUT/summary.log"

run_preset() {
  local tag="$1"
  local model="$2"
  local hc="$3"
  local moe="$4"
  local do_copy="${5:-1}"
  echo "--- PRESET: $tag (hc=$hc moe=$moe) ---" | tee -a "$OUT/summary.log"

  "$BIN" eval-ppl --model "$model" --ane-models off --kv-bits 8 --hc-bits "$hc" --moe-bits "$moe" \
    --no-dflash --mtp off --tokens-file bench/results/eval_512_tokens.csv --prefix-len 512 \
    --eval-ref bench/results/ref_gpu_512.bin > "$OUT/${tag}_ppl512.log" 2>&1
  echo "  [ppl512] $(tail -n 1 "$OUT/${tag}_ppl512.log")" | tee -a "$OUT/summary.log"

  "$BIN" eval-ppl --model "$model" --ane-models off --kv-bits 8 --hc-bits "$hc" --moe-bits "$moe" \
    --no-dflash --mtp off --tokens-file bench/results/eval_16k_tokens.csv --prefix-len 16384 \
    --eval-ref bench/results/ref_gpu_16k.bin > "$OUT/${tag}_ppl16k.log" 2>&1
  echo "  [ppl16k] $(tail -n 1 "$OUT/${tag}_ppl16k.log")" | tee -a "$OUT/summary.log"

  MOMETAL_MTL4_FEEDBACK=1 "$BIN" bench --model "$model" --ane-models off --kv-bits 8 --hc-bits "$hc" --moe-bits "$moe" \
    --no-dflash --mtp off --no-pld --prompt-tokens 512 --gen-tokens 512 > "$OUT/${tag}_m1.log" 2>&1
  echo "  [M1]     $(grep 'Decode:' "$OUT/${tag}_m1.log")" | tee -a "$OUT/summary.log"

  MOMETAL_MTL4_FEEDBACK=1 "$BIN" bench --model "$model" --ane-models off --kv-bits 8 --hc-bits "$hc" --moe-bits "$moe" \
    --dflash "$DFLASH" --prompt-tokens 512 --gen-tokens 512 > "$OUT/${tag}_df.log" 2>&1
  echo "  [DF]     $(grep 'Decode:' "$OUT/${tag}_df.log") | $(grep 'Spec:' "$OUT/${tag}_df.log")" | tee -a "$OUT/summary.log"

  if [ "$do_copy" = "1" ]; then
    MOMETAL_MTL4_FEEDBACK=1 MOMETAL_QWEN4_MTP_TRACE=1 "$BIN" run --model "$model" --ane-models off --kv-bits 8 --hc-bits "$hc" --moe-bits "$moe" \
      --dflash "$DFLASH" --max-tokens 1200 --temp 0 --prompt "$COPY_P" > "$OUT/${tag}_copy.out" 2>"$OUT/${tag}_copy.err"
    echo "  [Copy16] $(grep '\[stats\]' "$OUT/${tag}_copy.err")" | tee -a "$OUT/summary.log"
  fi
}

# 1. Baseline zero-regression check
run_preset "q4g32_hc8" "$M32" 8 auto 1
# 2. Q4_g64_cal with Q8_HC, Q6_HC, Q4_HC
run_preset "q4g64_hc8" "$M64" 8 auto 1
run_preset "q4g64_hc6" "$M64" 6 auto 0
run_preset "q4g64_hc4" "$M64" 4 auto 1
# 3. Q3_MoE with Q6_HC, Q4_HC
run_preset "q3_hc6"    "$M32" 6 3 1
run_preset "q3_hc4"    "$M32" 4 3 0
# 4. Q2.5_MoE with Q6_HC, Q4_HC
run_preset "q25_hc6"   "$M32" 6 2.5 1
run_preset "q25_hc4"   "$M32" 4 2.5 1

echo "=== 5. STAGE ROOFLINE PROFILE (M=1 & M=16 for Q4_g64_hc8, Q3_hc6, Q25_hc4) ===" | tee -a "$OUT/summary.log"
for spec in "q4g64_hc8|$M64|8|auto" "q3_hc6|$M32|6|3" "q25_hc4|$M32|4|2.5"; do
  IFS='|' read -r tag mod hc moe <<< "$spec"
  MOMETAL_QWEN4_PROFILE=1 "$BIN" bench --model "$mod" --ane-models off --kv-bits 8 --hc-bits "$hc" --moe-bits "$moe" \
    --no-dflash --mtp off --no-pld --prompt-tokens 512 --gen-tokens 128 > "$OUT/${tag}_prof_m1.log" 2>&1
  MOMETAL_QWEN4_PROFILE=2 "$BIN" run --model "$mod" --ane-models off --kv-bits 8 --hc-bits "$hc" --moe-bits "$moe" \
    --dflash "$DFLASH" --max-tokens 400 --temp 0 --prompt "$COPY_P" >/dev/null 2>"$OUT/${tag}_prof_m16.log"
  echo "  [prof $tag]" | tee -a "$OUT/summary.log"
  python3 bench/results/roofline/agg_prof.py "$OUT/${tag}_prof_m1.log" "$OUT/${tag}_prof_m16.log" | tee -a "$OUT/summary.log"
done

echo "=== 6. COPY M=16 TRACES ===" | tee -a "$OUT/summary.log"
python3 bench/results/roofline/agg_trace.py "$OUT/q4g32_hc8_copy.err" "$OUT/q4g64_hc8_copy.err" "$OUT/q3_hc6_copy.err" "$OUT/q25_hc4_copy.err" | tee -a "$OUT/summary.log"

echo "=== SWAP END ===" | tee -a "$OUT/summary.log"
sysctl -n vm.swapusage | tee -a "$OUT/summary.log"
echo "QUANT_GATE_DONE" | tee -a "$OUT/summary.log"
