#!/usr/bin/env bash
set -euo pipefail
ROOT="/Users/dev/projects/rolottr/qwen4-m4-maxxing"
cd "$ROOT"
OUT="$ROOT/bench/results/w1_metal_moe"
mkdir -p "$OUT"
BIN="$ROOT/vendor/mometal/build/mometal"
MODEL="$ROOT/models/donedynamics-qwen4-mlx-4bit"
DFLASH="$(ls -dt "$HOME/.cache/huggingface/hub/models--incoai--Qwen4-35B-A3B-DFlash2/snapshots/"* | head -n 1)"

cleanup_lock() {
  rm -f "$ROOT/bench/.gpu_busy"
}
trap cleanup_lock EXIT

echo "bench-gate: w1_metal_moe (884ba8e)" > "$ROOT/bench/.gpu_busy"
pkill -f "mometal serve" 2>/dev/null || true
sleep 2

echo "=== SWAP START ===" | tee "$OUT/summary.log"
sysctl -n vm.swapusage | tee -a "$OUT/summary.log"

echo "=== 1. CTEST ===" | tee -a "$OUT/summary.log"
ctest --test-dir "$ROOT/vendor/mometal/build" --output-on-failure > "$OUT/ctest.log" 2>&1 || true
grep -E "Passed|Failed|Skipped|tests passed|\[FAIL\]" "$OUT/ctest.log" | tee -a "$OUT/summary.log"

echo "=== 2. EVAL-PPL (512 & 16k) ===" | tee -a "$OUT/summary.log"
P512=$(python3 -c "import os; n=len(open('bench/results/eval_512_tokens.csv').read().strip().split(',')); r=os.path.getsize('bench/results/ref_gpu_512.bin')//2072; print(n-r)")
P16K=$(python3 -c "import os; n=len(open('bench/results/eval_16k_tokens.csv').read().strip().split(',')); r=os.path.getsize('bench/results/ref_gpu_16k.bin')//2072; print(n-r)")
echo "prefix_len 512=$P512 16k=$P16K" | tee -a "$OUT/summary.log"
"$BIN" eval-ppl --model "$MODEL" --ane-models off --kv-bits 8 --moe-batched grouped \
  --tokens-file bench/results/eval_512_tokens.csv --prefix-len "$P512" --eval-ref bench/results/ref_gpu_512.bin \
  > "$OUT/ppl_512.log" 2>&1
grep -E "PPL|KL|Top|scored|nll|tokens|Match" "$OUT/ppl_512.log" | tail -10 | tee -a "$OUT/summary.log"

"$BIN" eval-ppl --model "$MODEL" --ane-models off --kv-bits 8 --moe-batched grouped \
  --tokens-file bench/results/eval_16k_tokens.csv --prefix-len "$P16K" --eval-ref bench/results/ref_gpu_16k.bin \
  > "$OUT/ppl_16k.log" 2>&1
grep -E "PPL|KL|Top|scored|nll|tokens|Match" "$OUT/ppl_16k.log" | tail -10 | tee -a "$OUT/summary.log"

echo "=== 3. GREEDY T=0 PARITY (CODING + COPY-EDIT) ===" | tee -a "$OUT/summary.log"
CODE_P="Write a concise, bug-free C++20 LRU cache class template LruCache<K, V> with O(1) get, put, and erase."
COPY_P="$(cat bench/results/roofline/copy_prompt.txt)"

"$BIN" run --model "$MODEL" --no-dflash --mtp off --no-pld --ane-models off --kv-bits 8 --temp 0 --max-tokens 256 --prompt "$CODE_P" > "$OUT/par_code_m1.txt" 2>"$OUT/par_code_m1.err"
"$BIN" run --model "$MODEL" --dflash "$DFLASH" --ane-models off --kv-bits 8 --moe-batched grouped --metal-runner mtl4 --temp 0 --max-tokens 256 --prompt "$CODE_P" > "$OUT/par_code_grp_m4.txt" 2>"$OUT/par_code_grp_m4.err"
"$BIN" run --model "$MODEL" --dflash "$DFLASH" --ane-models off --kv-bits 8 --moe-batched per-slot --metal-runner mtl4 --temp 0 --max-tokens 256 --prompt "$CODE_P" > "$OUT/par_code_ps_m4.txt" 2>"$OUT/par_code_ps_m4.err"
"$BIN" run --model "$MODEL" --dflash "$DFLASH" --ane-models off --kv-bits 8 --moe-batched grouped --metal-runner mtl3 --temp 0 --max-tokens 256 --prompt "$CODE_P" > "$OUT/par_code_grp_m3.txt" 2>"$OUT/par_code_grp_m3.err"

for f in par_code_grp_m4 par_code_ps_m4 par_code_grp_m3; do
  if diff -q "$OUT/par_code_m1.txt" "$OUT/$f.txt" >/dev/null; then
    echo "PARITY_CODE $f: EXACT_MATCH" | tee -a "$OUT/summary.log"
  else
    echo "PARITY_CODE $f: MISMATCH" | tee -a "$OUT/summary.log"
    diff -u "$OUT/par_code_m1.txt" "$OUT/$f.txt" | head -20 | tee -a "$OUT/summary.log"
  fi
done

"$BIN" run --model "$MODEL" --no-dflash --mtp off --no-pld --ane-models off --kv-bits 8 --temp 0 --max-tokens 512 --prompt "$COPY_P" > "$OUT/par_copy_m1.txt" 2>"$OUT/par_copy_m1.err"
"$BIN" run --model "$MODEL" --dflash "$DFLASH" --ane-models off --kv-bits 8 --moe-batched grouped --metal-runner mtl4 --temp 0 --max-tokens 512 --prompt "$COPY_P" > "$OUT/par_copy_grp_m4.txt" 2>"$OUT/par_copy_grp_m4.err"
"$BIN" run --model "$MODEL" --dflash "$DFLASH" --ane-models off --kv-bits 8 --moe-batched per-slot --metal-runner mtl4 --temp 0 --max-tokens 512 --prompt "$COPY_P" > "$OUT/par_copy_ps_m4.txt" 2>"$OUT/par_copy_ps_m4.err"
"$BIN" run --model "$MODEL" --dflash "$DFLASH" --ane-models off --kv-bits 8 --moe-batched grouped --metal-runner mtl3 --temp 0 --max-tokens 512 --prompt "$COPY_P" > "$OUT/par_copy_grp_m3.txt" 2>"$OUT/par_copy_grp_m3.err"

for f in par_copy_grp_m4 par_copy_ps_m4 par_copy_grp_m3; do
  if diff -q "$OUT/par_copy_m1.txt" "$OUT/$f.txt" >/dev/null; then
    echo "PARITY_COPY $f: EXACT_MATCH" | tee -a "$OUT/summary.log"
  else
    echo "PARITY_COPY $f: MISMATCH" | tee -a "$OUT/summary.log"
    diff -u "$OUT/par_copy_m1.txt" "$OUT/$f.txt" | head -20 | tee -a "$OUT/summary.log"
  fi
done

echo "=== 4. A/B BENCHMARKS (QUIET GPU) ===" | tee -a "$OUT/summary.log"
# Raw M=1: mtl4 vs mtl3
MOMETAL_MTL4_FEEDBACK=1 "$BIN" bench --model "$MODEL" --no-dflash --mtp off --no-pld --ane-models off --kv-bits 8 --metal-runner mtl4 --prompt-tokens 512 --gen-tokens 512 > "$OUT/bench_m1_mtl4.log" 2>&1
MOMETAL_MTL4_FEEDBACK=1 "$BIN" bench --model "$MODEL" --no-dflash --mtp off --no-pld --ane-models off --kv-bits 8 --metal-runner mtl3 --prompt-tokens 512 --gen-tokens 512 > "$OUT/bench_m1_mtl3.log" 2>&1
echo "[M1 mtl4] $(grep 'Decode:' "$OUT/bench_m1_mtl4.log")" | tee -a "$OUT/summary.log"
echo "[M1 mtl3] $(grep 'Decode:' "$OUT/bench_m1_mtl3.log")" | tee -a "$OUT/summary.log"

# DFlash2 dyn + fixed M=8: grouped vs per-slot, mtl4 vs mtl3
for mb in grouped per-slot; do
  for mr in mtl4 mtl3; do
    if [ "$mb" = "per-slot" ] && [ "$mr" = "mtl3" ]; then continue; fi
    MOMETAL_MTL4_FEEDBACK=1 MOMETAL_QWEN4_MTP_TRACE=1 "$BIN" bench --model "$MODEL" --dflash "$DFLASH" --ane-models off --kv-bits 8 --moe-batched "$mb" --metal-runner "$mr" --prompt-tokens 512 --gen-tokens 512 > "$OUT/bench_df_dyn_${mb}_${mr}.log" 2>&1
    echo "[DF dyn $mb $mr] $(grep 'Decode:' "$OUT/bench_df_dyn_${mb}_${mr}.log") | $(grep 'Spec:' "$OUT/bench_df_dyn_${mb}_${mr}.log")" | tee -a "$OUT/summary.log"

    MOMETAL_MTL4_FEEDBACK=1 MOMETAL_QWEN4_DYN_M=0 MOMETAL_QWEN4_MTP_TRACE=1 "$BIN" bench --model "$MODEL" --dflash "$DFLASH" --ane-models off --kv-bits 8 --moe-batched "$mb" --metal-runner "$mr" --prompt-tokens 512 --gen-tokens 512 > "$OUT/bench_df_m8_${mb}_${mr}.log" 2>&1
    echo "[DF M8 $mb $mr] $(grep 'Decode:' "$OUT/bench_df_m8_${mb}_${mr}.log") | $(grep 'Spec:' "$OUT/bench_df_m8_${mb}_${mr}.log")" | tee -a "$OUT/summary.log"

    MOMETAL_MTL4_FEEDBACK=1 MOMETAL_QWEN4_MTP_TRACE=1 "$BIN" run --model "$MODEL" --dflash "$DFLASH" --ane-models off --kv-bits 8 --moe-batched "$mb" --metal-runner "$mr" --max-tokens 1200 --temp 0 --prompt "$COPY_P" > "$OUT/run_copy_${mb}_${mr}.out" 2>"$OUT/run_copy_${mb}_${mr}.err"
    echo "[Copy M16 $mb $mr] $(grep '\[stats\]' "$OUT/run_copy_${mb}_${mr}.err")" | tee -a "$OUT/summary.log"
  done
done

echo "=== 5. ROOFLINE STAGE PROFILE (M=1, M=8, M=16 grouped vs per-slot) ===" | tee -a "$OUT/summary.log"
MOMETAL_QWEN4_PROFILE=1 "$BIN" bench --model "$MODEL" --no-dflash --mtp off --no-pld --ane-models off --kv-bits 8 --moe-batched grouped --prompt-tokens 512 --gen-tokens 128 > "$OUT/prof_m1.log" 2>&1
MOMETAL_QWEN4_PROFILE=2 MOMETAL_QWEN4_DYN_M=0 "$BIN" bench --model "$MODEL" --dflash "$DFLASH" --ane-models off --kv-bits 8 --moe-batched grouped --prompt-tokens 512 --gen-tokens 256 > "$OUT/prof_df_grp.log" 2>&1
MOMETAL_QWEN4_PROFILE=2 "$BIN" run --model "$MODEL" --dflash "$DFLASH" --ane-models off --kv-bits 8 --moe-batched grouped --max-tokens 800 --temp 0 --prompt "$COPY_P" > /dev/null 2>"$OUT/prof_copy_grp.log"
MOMETAL_QWEN4_PROFILE=2 "$BIN" run --model "$MODEL" --dflash "$DFLASH" --ane-models off --kv-bits 8 --moe-batched per-slot --max-tokens 800 --temp 0 --prompt "$COPY_P" > /dev/null 2>"$OUT/prof_copy_ps.log"

python3 bench/results/roofline/agg_prof.py "$OUT/prof_m1.log" "$OUT/prof_df_grp.log" "$OUT/prof_copy_grp.log" | tee "$OUT/prof_grp_agg.txt" | tee -a "$OUT/summary.log"
echo "--- per-slot copy ---" | tee -a "$OUT/summary.log"
python3 bench/results/roofline/agg_prof.py "$OUT/prof_copy_ps.log" | tee "$OUT/prof_ps_agg.txt" | tee -a "$OUT/summary.log"
echo "--- traces ---" | tee -a "$OUT/summary.log"
python3 bench/results/roofline/agg_trace.py "$OUT/bench_df_m8_grouped_mtl4.log" "$OUT/bench_df_m8_per-slot_mtl4.log" "$OUT/run_copy_grouped_mtl4.err" "$OUT/run_copy_per-slot_mtl4.err" "$OUT/run_copy_grouped_mtl3.err" | tee "$OUT/trace_agg.txt" | tee -a "$OUT/summary.log"

echo "=== 6. HTTP SERVER SMOKE + STRESS ===" | tee -a "$OUT/summary.log"
nohup "$BIN" serve --model "$MODEL" --dflash "$DFLASH" --ane-models off --kv-bits 8 --moe-batched grouped --metal-runner mtl4 --model-name "donedynamics/Qwen4-35B-A3B-MLX-4bit" --host 127.0.0.1 --port 8089 > "$OUT/serve_8089.log" 2>&1 &
SPID=$!
for i in $(seq 1 60); do
  if curl -s -m 2 http://127.0.0.1:8089/v1/models >/dev/null 2>&1; then break; fi
  sleep 0.5
done
python3 scripts/smoke_prompt.py --url http://127.0.0.1:8089/v1/chat/completions --model "donedynamics/Qwen4-35B-A3B-MLX-4bit" --out bench/results/w1_metal_moe_smoke.json | tee -a "$OUT/summary.log"
python3 scripts/stress_probe.py --url http://127.0.0.1:8089/v1/chat/completions --model "donedynamics/Qwen4-35B-A3B-MLX-4bit" --out bench/results/w1_metal_moe_stress.json | tee -a "$OUT/summary.log"

echo "=== SWAP END ===" | tee -a "$OUT/summary.log"
sysctl -n vm.swapusage | tee -a "$OUT/summary.log"
echo "ALL_DONE SPID=$SPID" | tee -a "$OUT/summary.log"
