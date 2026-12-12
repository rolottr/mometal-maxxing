#!/usr/bin/env bash
set -euo pipefail
ROOT="/Users/dev/projects/rolottr/qwen4-m4-maxxing"
cd "$ROOT"
OUT="$ROOT/bench/results/w2_quant"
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

echo "bench-gate: w2_quant (be0e382)" > "$ROOT/bench/.gpu_busy"
pkill -f "mometal serve" 2>/dev/null || true
sleep 2

echo "=== SWAP START ===" | tee "$OUT/summary.log"
sysctl -n vm.swapusage | tee -a "$OUT/summary.log"

echo "=== 1. CTEST ===" | tee -a "$OUT/summary.log"
ctest --test-dir "$ROOT/vendor/mometal/build" --output-on-failure > "$OUT/ctest.log" 2>&1 || true
grep -E "Passed|Failed|Skipped|tests passed|\[FAIL\]" "$OUT/ctest.log" | tee -a "$OUT/summary.log"

echo "=== 2. LOSSLESS TARGET PPL + DFLASH-BITS 4 vs AUTO (Q4_g32 + Q8_HC + Q8_HEAD) ===" | tee -a "$OUT/summary.log"
"$BIN" eval-ppl --model "$M32" --ane-models off --kv-bits 8 --hc-bits 8 --head-bits 8 --dflash-bits 4 \
  --no-dflash --mtp off --tokens-file bench/results/eval_512_tokens.csv --prefix-len 512 \
  --eval-ref bench/results/ref_gpu_512.bin > "$OUT/lossless_ppl512.log" 2>&1
echo "  [ppl512 h8 df4] $(tail -n 1 "$OUT/lossless_ppl512.log")" | tee -a "$OUT/summary.log"

for dfb in auto 4; do
  MOMETAL_MTL4_FEEDBACK=1 MOMETAL_QWEN4_MTP_TRACE=1 "$BIN" bench --model "$M32" --dflash "$DFLASH" --ane-models off --kv-bits 8 --hc-bits 8 --head-bits 8 --dflash-bits "$dfb" --prompt-tokens 512 --gen-tokens 512 > "$OUT/g32_t0_df${dfb}.log" 2>&1
  echo "  [g32 T=0 df=$dfb]   $(grep 'Decode:' "$OUT/g32_t0_df${dfb}.log") | $(grep 'Spec:' "$OUT/g32_t0_df${dfb}.log")" | tee -a "$OUT/summary.log"
  MOMETAL_MTL4_FEEDBACK=1 "$BIN" bench --model "$M32" --dflash "$DFLASH" --ane-models off --kv-bits 8 --hc-bits 8 --head-bits 8 --dflash-bits "$dfb" --temp 0.7 --presence-penalty 1.5 --prompt-tokens 512 --gen-tokens 512 > "$OUT/g32_t07_df${dfb}.log" 2>&1
  echo "  [g32 T=0.7 df=$dfb] $(grep 'Decode:' "$OUT/g32_t07_df${dfb}.log") | $(grep 'Spec:' "$OUT/g32_t07_df${dfb}.log")" | tee -a "$OUT/summary.log"
done
echo "  [df draft ms compare auto vs 4]" | tee -a "$OUT/summary.log"
python3 bench/results/roofline/agg_trace.py "$OUT/g32_t0_dfauto.log" "$OUT/g32_t0_df4.log" | grep -E "^==|M= 4|M= 8" | tee -a "$OUT/summary.log"

run_preset() {
  local tag="$1"
  local mod="$2"
  local hc="$3"
  local moe="$4"
  local hb="$5"
  local dfb="$6"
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

  MOMETAL_MTL4_FEEDBACK=1 MOMETAL_QWEN4_MTP_TRACE=1 "$BIN" run --model "$mod" --ane-models off --kv-bits 8 --hc-bits "$hc" --moe-bits "$moe" --head-bits "$hb" --dflash-bits "$dfb" \
    --dflash "$DFLASH" --max-tokens 1200 --temp 0 --prompt "$COPY_P" > "$OUT/${tag}_copy.out" 2>"$OUT/${tag}_copy.err"
  echo "  [Copy16] $(grep '\[stats\]' "$OUT/${tag}_copy.err")" | tee -a "$OUT/summary.log"
}

echo "=== 3. HEAD & HC SWEEP ON Q4_g64_cal + REDESIGNED Q3 / Q2.5 ===" | tee -a "$OUT/summary.log"
run_preset "g64_hc6_h8_df4" "$M64" 6 auto 8 4
run_preset "g64_hc6_h6_df4" "$M64" 6 auto 6 4
run_preset "g64_hc4_h6_df4" "$M64" 4 auto 6 4
run_preset "g64_hc4_h4_df4" "$M64" 4 auto 4 4
run_preset "q3_hc6_h6_df4"  "$M32" 6 3    6 4
run_preset "q25_hc4_h4_df4" "$M32" 4 2.5  4 4

echo "=== 4. STAGE ROOFLINE PROFILE (v11 Q6_HC, Q6/Q4 head, v2 Q3 & Q2.5 MoE) ===" | tee -a "$OUT/summary.log"
for spec in \
  "g64_hc6_h6|$M64|6|auto|6" \
  "g64_hc4_h4|$M64|4|auto|4" \
  "q3_hc6_h6|$M32|6|3|6" \
  "q25_hc4_h4|$M32|4|2.5|4"; do
  IFS='|' read -r tag mod hc moe hb <<< "$spec"
  MOMETAL_QWEN4_PROFILE=1 "$BIN" bench --model "$mod" --ane-models off --kv-bits 8 --hc-bits "$hc" --moe-bits "$moe" --head-bits "$hb" \
    --no-dflash --mtp off --no-pld --prompt-tokens 512 --gen-tokens 128 > "$OUT/${tag}_prof_m1.log" 2>&1
  MOMETAL_QWEN4_PROFILE=2 "$BIN" run --model "$mod" --ane-models off --kv-bits 8 --hc-bits "$hc" --moe-bits "$moe" --head-bits "$hb" \
    --dflash "$DFLASH" --max-tokens 400 --temp 0 --prompt "$COPY_P" >/dev/null 2>"$OUT/${tag}_prof_m16.log"
  echo "  [prof $tag]" | tee -a "$OUT/summary.log"
  python3 bench/results/roofline/agg_prof.py "$OUT/${tag}_prof_m1.log" "$OUT/${tag}_prof_m16.log" | tee -a "$OUT/summary.log"
done

echo "=== SWAP END ===" | tee -a "$OUT/summary.log"
sysctl -n vm.swapusage | tee -a "$OUT/summary.log"
echo "W2_QUANT_GATE_DONE" | tee -a "$OUT/summary.log"
