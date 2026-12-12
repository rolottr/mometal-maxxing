#!/usr/bin/env bash
set -euo pipefail
ROOT="/Users/dev/projects/rolottr/qwen4-m4-maxxing"
cd "$ROOT"
OUT="$ROOT/bench/results/w1_tree"
mkdir -p "$OUT"
BIN="$ROOT/vendor/mometal/build/mometal"
MODEL="$ROOT/models/donedynamics-qwen4-mlx-4bit"
DFLASH="$(ls -dt "$HOME/.cache/huggingface/hub/models--incoai--Qwen4-35B-A3B-DFlash2/snapshots/"* | head -n 1)"
COPY_P="$(cat bench/results/roofline/copy_prompt.txt)"
CODE_P="Write a concise, bug-free C++20 LRU cache class template LruCache<K, V> with O(1) get, put, and erase."

cleanup_lock() {
  rm -f "$ROOT/bench/.gpu_busy"
}
trap cleanup_lock EXIT

echo "bench-gate: w1_tree (63175ef)" > "$ROOT/bench/.gpu_busy"
pkill -f "mometal serve" 2>/dev/null || true
sleep 2

echo "=== SWAP START ===" | tee "$OUT/summary.log"
sysctl -n vm.swapusage | tee -a "$OUT/summary.log"

echo "=== 1. CTEST ===" | tee -a "$OUT/summary.log"
ctest --test-dir "$ROOT/vendor/mometal/build" --output-on-failure > "$OUT/ctest.log" 2>&1 || true
grep -E "Passed|Failed|Skipped|tests passed|\[FAIL\]" "$OUT/ctest.log" | tee -a "$OUT/summary.log"

echo "=== 2. EVAL-PPL 512 ===" | tee -a "$OUT/summary.log"
"$BIN" eval-ppl --model "$MODEL" --ane-models off --kv-bits 8 --no-dflash --mtp off \
  --tokens-file bench/results/eval_512_tokens.csv --prefix-len 512 --eval-ref bench/results/ref_gpu_512.bin \
  > "$OUT/ppl_512.log" 2>&1
tail -n 1 "$OUT/ppl_512.log" | tee -a "$OUT/summary.log"

echo "=== 3. GREEDY T=0 PARITY (CODING + COPY-EDIT) ===" | tee -a "$OUT/summary.log"
"$BIN" run --model "$MODEL" --no-dflash --mtp off --no-pld --ane-models off --kv-bits 8 --temp 0 --max-tokens 256 --prompt "$CODE_P" > "$OUT/par_code_m1.txt" 2>"$OUT/par_code_m1.err"
for sm in chain8 tree16 tree24 auto; do
  "$BIN" run --model "$MODEL" --dflash "$DFLASH" --ane-models off --kv-bits 8 --spec-mode "$sm" --temp 0 --max-tokens 256 --prompt "$CODE_P" > "$OUT/par_code_${sm}.txt" 2>"$OUT/par_code_${sm}.err"
  if diff -q "$OUT/par_code_m1.txt" "$OUT/par_code_${sm}.txt" >/dev/null; then
    echo "PARITY_CODE $sm vs m1: EXACT | $(grep '\[stats\]' "$OUT/par_code_${sm}.err")" | tee -a "$OUT/summary.log"
  else
    echo "PARITY_CODE $sm vs m1: DIFF ($(diff -u "$OUT/par_code_m1.txt" "$OUT/par_code_${sm}.txt" | grep -c '^[+-]' || true) lines) | $(grep '\[stats\]' "$OUT/par_code_${sm}.err")" | tee -a "$OUT/summary.log"
  fi
done

"$BIN" run --model "$MODEL" --no-dflash --mtp off --no-pld --ane-models off --kv-bits 8 --temp 0 --max-tokens 512 --prompt "$COPY_P" > "$OUT/par_copy_m1.txt" 2>"$OUT/par_copy_m1.err"
for sm in chain8 copy32 auto; do
  "$BIN" run --model "$MODEL" --dflash "$DFLASH" --ane-models off --kv-bits 8 --spec-mode "$sm" --temp 0 --max-tokens 512 --prompt "$COPY_P" > "$OUT/par_copy_${sm}.txt" 2>"$OUT/par_copy_${sm}.err"
  if diff -q "$OUT/par_copy_m1.txt" "$OUT/par_copy_${sm}.txt" >/dev/null; then
    echo "PARITY_COPY $sm vs m1: EXACT | $(grep '\[stats\]' "$OUT/par_copy_${sm}.err")" | tee -a "$OUT/summary.log"
  else
    echo "PARITY_COPY $sm vs m1: DIFF | $(grep '\[stats\]' "$OUT/par_copy_${sm}.err")" | tee -a "$OUT/summary.log"
  fi
done

echo "=== 4. A/B BENCHMARKS (M=1, T=0 SPEC MODES, T=0.7 PP=1.5, COPY M=16 vs M=32) ===" | tee -a "$OUT/summary.log"
MOMETAL_MTL4_FEEDBACK=1 "$BIN" bench --model "$MODEL" --no-dflash --mtp off --no-pld --ane-models off --kv-bits 8 --prompt-tokens 512 --gen-tokens 512 > "$OUT/bench_m1.log" 2>&1
echo "[M1 raw] $(grep 'Decode:' "$OUT/bench_m1.log")" | tee -a "$OUT/summary.log"

for spec in \
  "chain8_b1|--spec-mode chain8 --df-chain-blocks 1" \
  "tree16_b1|--spec-mode tree16 --df-chain-blocks 1" \
  "tree16_b2|--spec-mode tree16 --df-chain-blocks 2" \
  "tree24_b2|--spec-mode tree24 --df-chain-blocks 2" \
  "auto_b2_dyn|--spec-mode auto --df-chain-blocks 2 --dyn-horizon" \
  "auto_b2_nodyn|--spec-mode auto --df-chain-blocks 2 --no-dyn-horizon"; do
  IFS='|' read -r tag flags <<< "$spec"
  MOMETAL_MTL4_FEEDBACK=1 "$BIN" bench --model "$MODEL" --dflash "$DFLASH" --ane-models off --kv-bits 8 $flags --prompt-tokens 512 --gen-tokens 512 > "$OUT/bench_t0_${tag}.log" 2>&1
  echo "[T=0 $tag] $(grep 'Decode:' "$OUT/bench_t0_${tag}.log") | $(grep 'Spec:' "$OUT/bench_t0_${tag}.log")" | tee -a "$OUT/summary.log"
done

for spec in \
  "chain8_b1|--spec-mode chain8 --df-chain-blocks 1" \
  "tree16_b2|--spec-mode tree16 --df-chain-blocks 2" \
  "tree24_b2|--spec-mode tree24 --df-chain-blocks 2" \
  "auto_b2|--spec-mode auto --df-chain-blocks 2"; do
  IFS='|' read -r tag flags <<< "$spec"
  MOMETAL_MTL4_FEEDBACK=1 "$BIN" bench --model "$MODEL" --dflash "$DFLASH" --ane-models off --kv-bits 8 $flags --temp 0.7 --presence-penalty 1.5 --prompt-tokens 512 --gen-tokens 512 > "$OUT/bench_t07_${tag}.log" 2>&1
  echo "[T=0.7 pp=1.5 $tag] $(grep 'Decode:' "$OUT/bench_t07_${tag}.log") | $(grep 'Spec:' "$OUT/bench_t07_${tag}.log")" | tee -a "$OUT/summary.log"
done

for spec in \
  "copy_m16|--spec-mode auto --max-verify-tokens 16" \
  "copy_m32_auto|--spec-mode auto --max-verify-tokens 32" \
  "copy_m32_force|--spec-mode copy32 --max-verify-tokens 32"; do
  IFS='|' read -r tag flags <<< "$spec"
  MOMETAL_MTL4_FEEDBACK=1 MOMETAL_QWEN4_MTP_TRACE=1 "$BIN" run --model "$MODEL" --dflash "$DFLASH" --ane-models off --kv-bits 8 $flags --max-tokens 1200 --temp 0 --prompt "$COPY_P" > "$OUT/${tag}.out" 2>"$OUT/${tag}.err"
  echo "[$tag] $(grep '\[stats\]' "$OUT/${tag}.err")" | tee -a "$OUT/summary.log"
done

echo "=== 5. ROOFLINE PROFILE (M=8, M=16, M=24, M=32) ===" | tee -a "$OUT/summary.log"
MOMETAL_QWEN4_PROFILE=2 "$BIN" run --model "$MODEL" --dflash "$DFLASH" --ane-models off --kv-bits 8 --spec-mode auto --max-verify-tokens 16 --max-tokens 400 --temp 0 --prompt "$COPY_P" >/dev/null 2>"$OUT/prof_m16.err"
MOMETAL_QWEN4_PROFILE=2 "$BIN" run --model "$MODEL" --dflash "$DFLASH" --ane-models off --kv-bits 8 --spec-mode copy32 --max-verify-tokens 32 --max-tokens 400 --temp 0 --prompt "$COPY_P" >/dev/null 2>"$OUT/prof_m32.err"
MOMETAL_QWEN4_PROFILE=2 "$BIN" bench --model "$MODEL" --dflash "$DFLASH" --ane-models off --kv-bits 8 --spec-mode tree24 --df-chain-blocks 2 --no-dyn-horizon --prompt-tokens 512 --gen-tokens 160 >"$OUT/prof_tree24.err" 2>&1
python3 bench/results/roofline/agg_prof.py "$OUT/prof_m16.err" "$OUT/prof_m32.err" "$OUT/prof_tree24.err" | tee -a "$OUT/summary.log"
echo "--- copy M16 vs M32 traces ---" | tee -a "$OUT/summary.log"
python3 bench/results/roofline/agg_trace.py "$OUT/copy_m16.err" "$OUT/copy_m32_auto.err" "$OUT/copy_m32_force.err" | tee -a "$OUT/summary.log"

echo "=== 6. HTTP SERVER SMOKE + STRESS ===" | tee -a "$OUT/summary.log"
ANE="$ROOT/models/donedynamics-ane-f16-r256"
nohup "$BIN" serve --model "$MODEL" --dflash "$DFLASH" --ane-models "$ANE" --ane-prefill on --kv-bits 8 --max-batch 4 --model-name "donedynamics/Qwen4-35B-A3B-MLX-4bit" --host 127.0.0.1 --port 8089 > "$OUT/serve_8089.log" 2>&1 &
SPID=$!
for i in $(seq 1 80); do
  if curl -s -m 2 http://127.0.0.1:8089/v1/engine/info >/dev/null 2>&1; then break; fi
  sleep 0.5
done
curl -s http://127.0.0.1:8089/v1/engine/info | head -c 400 | tee -a "$OUT/summary.log"; echo "" | tee -a "$OUT/summary.log"
python3 scripts/smoke_prompt.py --url http://127.0.0.1:8089/v1/chat/completions --model "donedynamics/Qwen4-35B-A3B-MLX-4bit" --json-out bench/results/w1_tree_smoke.json | tee -a "$OUT/summary.log"
python3 scripts/stress_probe.py --url http://127.0.0.1:8089/v1/chat/completions --model "donedynamics/Qwen4-35B-A3B-MLX-4bit" --json-out bench/results/w1_tree_stress.json | tee -a "$OUT/summary.log"

echo "=== SWAP END ===" | tee -a "$OUT/summary.log"
sysctl -n vm.swapusage | tee -a "$OUT/summary.log"
echo "TREE_GATE_DONE SPID=$SPID" | tee -a "$OUT/summary.log"
