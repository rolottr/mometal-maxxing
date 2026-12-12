#!/usr/bin/env bash
set -euo pipefail
ROOT="/Users/dev/projects/rolottr/qwen4-m4-maxxing"
cd "$ROOT"
OUT="$ROOT/bench/results/w3_quant"
mkdir -p "$OUT"
BIN="$ROOT/vendor/mometal/build/mometal"
M64="$ROOT/models/donedynamics-qwen4-mlx-4bit-g64-cal"
MFULL="$ROOT/models/donedynamics-qwen4-mlx-4bit-g64-full"
DFLASH="$(ls -dt "$HOME/.cache/huggingface/hub/models--incoai--Qwen4-35B-A3B-DFlash2/snapshots/"* | head -n 1)"
COPY_P="$(cat bench/results/roofline/copy_prompt.txt)"

cleanup_lock() {
  rm -f "$ROOT/bench/.gpu_busy"
}
trap cleanup_lock EXIT

echo "bench-gate: w3_quant (5025504)" > "$ROOT/bench/.gpu_busy"
pkill -f "mometal serve" 2>/dev/null || true
sleep 2

echo "=== SWAP START ===" | tee "$OUT/summary.log"
sysctl -n vm.swapusage | tee -a "$OUT/summary.log"

echo "=== 1. TARGETED TESTS ===" | tee -a "$OUT/summary.log"
for t in test_quant_max test_e2e_synthetic test_qwen4_tree test_qwen4_batch; do
  "$ROOT/vendor/mometal/build/$t" > "$OUT/${t}.log" 2>&1
  echo "  [$t] $(tail -n 2 "$OUT/${t}.log" | tr '\n' ' ')" | tee -a "$OUT/summary.log"
done

run_p() {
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
  # warm up mmap once with short 32-tok decode if first load of new checkpoint, then measure 512-tok M=1
  MOMETAL_MTL4_FEEDBACK=1 "$BIN" bench --model "$mod" --ane-models off --kv-bits 8 --hc-bits "$hc" --moe-bits "$moe" --head-bits "$hb" --dflash-bits "$dfb" \
    --no-dflash --mtp off --no-pld --prompt-tokens 512 --gen-tokens 512 > "$OUT/${tag}_m1.log" 2>&1
  echo "  [M1]     $(grep 'Decode:' "$OUT/${tag}_m1.log")" | tee -a "$OUT/summary.log"
  MOMETAL_MTL4_FEEDBACK=1 "$BIN" bench --model "$mod" --ane-models off --kv-bits 8 --hc-bits "$hc" --moe-bits "$moe" --head-bits "$hb" --dflash-bits "$dfb" \
    --dflash "$DFLASH" --prompt-tokens 512 --gen-tokens 512 > "$OUT/${tag}_df.log" 2>&1
  echo "  [DF]     $(grep 'Decode:' "$OUT/${tag}_df.log") | $(grep 'Spec:' "$OUT/${tag}_df.log")" | tee -a "$OUT/summary.log"
  MOMETAL_MTL4_FEEDBACK=1 "$BIN" run --model "$mod" --ane-models off --kv-bits 8 --hc-bits "$hc" --moe-bits "$moe" --head-bits "$hb" --dflash-bits "$dfb" \
    --dflash "$DFLASH" --max-tokens 1200 --temp 0 --prompt "$COPY_P" >/dev/null 2>"$OUT/${tag}_copy.err"
  echo "  [Copy16] $(grep '\[stats\]' "$OUT/${tag}_copy.err")" | tee -a "$OUT/summary.log"
}

run_p "g64cal_hc4_h4_df4"     "$M64"   4 auto 4 4
run_p "g64full_hc8_h8_df4"    "$MFULL" 8 auto 8 4
run_p "g64full_hc6_h6_df4"    "$MFULL" 6 auto 6 4
run_p "g64full_hc4_h4_df4"    "$MFULL" 4 auto 4 4
run_p "g64full_q3_hc4_h4_df4" "$MFULL" 4 3    4 4

echo "=== 2. STAGE ROOFLINE PROFILE (Q4_HEAD 160B SB & g64-full) ===" | tee -a "$OUT/summary.log"
for spec in "g64cal_hc4_h4|$M64|4|auto|4" "g64full_hc4_h4|$MFULL|4|auto|4" "g64full_q3_hc4_h4|$MFULL|4|3|4"; do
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
echo "W3_QUANT_GATE_DONE" | tee -a "$OUT/summary.log"
