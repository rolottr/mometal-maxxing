#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

MODEL_DIR="${MODEL_DIR:-$ROOT/models/donedynamics-qwen4-mlx-4bit}"
DRAFT_DIR="${DRAFT_DIR:-$(ls -dt "$HOME/.cache/huggingface/hub/models--RadixArk--Qwen4-35B-A3B-Dflash2/snapshots/"* | head -n 1)}"
PORT="${PORT:-8088}"

exec "$ROOT/scripts/run_splash.sh" serve \
  --model "donedynamics/Qwen4-35B-A3B-MLX-4bit" \
  --model-dir "$MODEL_DIR" \
  --draft-model "$DRAFT_DIR" \
  --language-only \
  --disable-ane \
  --host 127.0.0.1 \
  --port "$PORT" \
  "$@"
