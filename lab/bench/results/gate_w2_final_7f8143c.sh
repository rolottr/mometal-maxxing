#!/usr/bin/env bash
set -euo pipefail
ROOT="/Users/dev/projects/rolottr/qwen4-m4-maxxing"
cd "$ROOT"
OUT="$ROOT/bench/results/w2_final"
mkdir -p "$OUT"
BIN="$ROOT/vendor/mometal/build/mometal"
M32="$ROOT/models/donedynamics-qwen4-mlx-4bit"
ANE="$ROOT/models/donedynamics-ane-f16-r256"
DFLASH="$(ls -dt "$HOME/.cache/huggingface/hub/models--incoai--Qwen4-35B-A3B-DFlash2/snapshots/"* | head -n 1)"

cleanup_lock() {
  rm -f "$ROOT/bench/.gpu_busy"
}
trap cleanup_lock EXIT

echo "bench-gate: w2_final_7f8143c" > "$ROOT/bench/.gpu_busy"
pkill -f "mometal serve" 2>/dev/null || true
sleep 2

HEAD_SHA=$(git -C "$ROOT/vendor/mometal" rev-parse --short HEAD)
echo "=== FINAL UNIFIED HEAD=$HEAD_SHA | SWAP START ===" | tee "$OUT/summary.log"
sysctl -n vm.swapusage | tee -a "$OUT/summary.log"

echo "=== 1. CTEST + MTL3 test_qwen4_batch (9/9) ===" | tee -a "$OUT/summary.log"
ctest --test-dir "$ROOT/vendor/mometal/build" --output-on-failure > "$OUT/ctest.log" 2>&1 || true
grep -E "Passed|Failed|Skipped|tests passed|\[FAIL\]" "$OUT/ctest.log" | tee -a "$OUT/summary.log"
MOMETAL_DISABLE_MTL4_QUEUE=1 "$ROOT/vendor/mometal/build/test_qwen4_batch" > "$OUT/batch_mtl3.log" 2>&1
echo "[test_qwen4_batch MTL3] $(tail -n 3 "$OUT/batch_mtl3.log" | tr '\n' ' ')" | tee -a "$OUT/summary.log"

echo "=== 2. START LIVE :8089 (--max-batch 4, ANE r256) ===" | tee -a "$OUT/summary.log"
nohup "$BIN" serve --model "$M32" --dflash "$DFLASH" --ane-models "$ANE" --ane-prefill on --kv-bits 8 --max-batch 4 --model-name "donedynamics/Qwen4-35B-A3B-MLX-4bit" --host 127.0.0.1 --port 8089 > "$OUT/serve_8089.log" 2>&1 &
for i in $(seq 1 80); do
  if curl -s -m 2 http://127.0.0.1:8089/v1/engine/info >/dev/null 2>&1; then break; fi
  sleep 0.5
done
curl -s http://127.0.0.1:8089/v1/engine/info | tee "$OUT/engine_info.json" | head -c 500 | tee -a "$OUT/summary.log"; echo "" | tee -a "$OUT/summary.log"

echo "=== 3. SMOKE + STRESS + BENCH_CONCURRENCY ===" | tee -a "$OUT/summary.log"
python3 scripts/smoke_prompt.py --url http://127.0.0.1:8089/v1/chat/completions --model "donedynamics/Qwen4-35B-A3B-MLX-4bit" --json-out bench/results/w2_final_smoke.json | tee -a "$OUT/summary.log"
python3 scripts/stress_probe.py --url http://127.0.0.1:8089/v1/chat/completions --model "donedynamics/Qwen4-35B-A3B-MLX-4bit" --json-out bench/results/w2_final_stress.json | tee -a "$OUT/summary.log"
python3 scripts/bench_concurrency.py --url http://127.0.0.1:8089/v1/chat/completions --model "donedynamics/Qwen4-35B-A3B-MLX-4bit" --json-out bench/results/w2_final_conc.json | tee -a "$OUT/summary.log"
grep "\[req\]" "$OUT/serve_8089.log" | tail -20 | tee -a "$OUT/summary.log"

echo "=== SWAP END ===" | tee -a "$OUT/summary.log"
sysctl -n vm.swapusage | tee -a "$OUT/summary.log"
echo "W2_FINAL_GATE_DONE" | tee -a "$OUT/summary.log"
