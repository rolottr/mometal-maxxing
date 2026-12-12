#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENGINE_DIR="$ROOT/vendor/mometal"
if [[ ! -d "$ENGINE_DIR" && -d "$ROOT/../src/models" ]]; then
  ENGINE_DIR="$ROOT/.."
fi
MOMETAL_BIN="${MOMETAL_BIN:-$ENGINE_DIR/build/mometal}"

MODEL_DIR="${MODEL_DIR:-$ROOT/models/donedynamics-qwen4-mlx-4bit}"
MODEL_NAME="${MODEL_NAME:-donedynamics/Qwen4-35B-A3B-MLX-4bit}"

if [[ -z "${DRAFT_DIR+x}" ]]; then
  DRAFT_DIR="$(ls -dt "$HOME/.cache/huggingface/hub/models--incoai--Qwen4-35B-A3B-DFlash2/snapshots/"* 2>/dev/null | head -n 1 || true)"
  if [[ -z "$DRAFT_DIR" ]]; then
    DRAFT_DIR="auto"
  fi
fi

if [[ -z "${ANE_MODELS+x}" ]]; then
  if [[ -d "$ROOT/models/donedynamics-ane-f16-r256" ]]; then
    ANE_MODELS="$ROOT/models/donedynamics-ane-f16-r256"
  elif [[ -d "$ROOT/models/donedynamics-ane-f16" ]]; then
    ANE_MODELS="$ROOT/models/donedynamics-ane-f16"
  else
    ANE_MODELS="off"
  fi
fi

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8089}"
ANE_PREFILL="${ANE_PREFILL:-}"
ANE_ROWS="${ANE_ROWS:-256}"
KV_BITS="${KV_BITS:-8}"
PLE_RESIDENT="${PLE_RESIDENT:-0}"
MTP_MODE="${MTP_MODE:-}"
LOOP_MODE="${LOOP_MODE:-}"
LOOP_DEPTH="${LOOP_DEPTH:-}"
CACHE_DIR="${CACHE_DIR:-}"

# Wave 1 & Wave 2 engine tuning overrides (auto-probed against binary --help for graceful degradation)
SPEC_MODE="${SPEC_MODE:-}"
MAX_VERIFY_TOKENS="${MAX_VERIFY_TOKENS:-}"
DF_CHAIN_BLOCKS="${DF_CHAIN_BLOCKS:-}"
DYN_HORIZON="${DYN_HORIZON:-}"
MOE_BITS="${MOE_BITS:-}"
HC_BITS="${HC_BITS:-}"
HEAD_BITS="${HEAD_BITS:-}"
DFLASH_BITS="${DFLASH_BITS:-}"
MOE_BATCHED="${MOE_BATCHED:-}"
METAL_RUNNER="${METAL_RUNNER:-}"
MAX_BATCH="${MAX_BATCH:-}"

HELP_OUT="$("$MOMETAL_BIN" serve --help 2>&1 || true)"

has_flag() {
  local flag="$1"
  grep -Eq "(^|[[:space:],])${flag}([[:space:],=]|$)" <<<"$HELP_OUT"
}

ARGS=(
  --model "$MODEL_DIR"
  --model-name "$MODEL_NAME"
  --kv-bits "$KV_BITS"
  --ane-models "$ANE_MODELS"
  --host "$HOST"
  --port "$PORT"
)

if [[ -n "$DRAFT_DIR" ]]; then
  ARGS+=(--dflash "$DRAFT_DIR")
fi

if [[ -n "$MTP_MODE" ]]; then
  ARGS+=(--mtp "$MTP_MODE")
fi

if [[ -n "$ANE_ROWS" && "$ANE_MODELS" != "off" ]]; then
  ARGS+=(--ane-rows "$ANE_ROWS")
fi

if [[ "$PLE_RESIDENT" == "1" || "$PLE_RESIDENT" == "true" ]]; then
  if has_flag "--ple-resident"; then
    ARGS+=(--ple-resident)
  else
    echo "[serve_mometal] skipping unsupported flag --ple-resident" >&2
  fi
fi

if [[ -n "$LOOP_MODE" ]]; then
  ARGS+=(--loop "$LOOP_MODE")
fi

if [[ -n "$LOOP_DEPTH" ]]; then
  ARGS+=(--loop-depth "$LOOP_DEPTH")
fi

if [[ -n "$CACHE_DIR" ]]; then
  ARGS+=(--cache-dir "$CACHE_DIR")
fi

add_opt_flag() {
  local flag="$1"
  local val="$2"
  if [[ -z "$val" ]]; then
    return
  fi
  if has_flag "$flag"; then
    ARGS+=("$flag" "$val")
  else
    echo "[serve_mometal] skipping unsupported flag $flag $val (binary predates this knob)" >&2
  fi
}

add_opt_flag "--spec-mode" "$SPEC_MODE"
add_opt_flag "--max-verify-tokens" "$MAX_VERIFY_TOKENS"
add_opt_flag "--df-chain-blocks" "$DF_CHAIN_BLOCKS"
add_opt_flag "--moe-bits" "$MOE_BITS"
add_opt_flag "--hc-bits" "$HC_BITS"
add_opt_flag "--head-bits" "$HEAD_BITS"
add_opt_flag "--dflash-bits" "$DFLASH_BITS"
add_opt_flag "--moe-batched" "$MOE_BATCHED"
add_opt_flag "--metal-runner" "$METAL_RUNNER"
add_opt_flag "--max-batch" "$MAX_BATCH"
add_opt_flag "--ane-prefill" "$ANE_PREFILL"

if [[ -n "$DYN_HORIZON" ]]; then
  if [[ "$DYN_HORIZON" == "1" || "$DYN_HORIZON" == "true" ]]; then
    if has_flag "--dyn-horizon"; then
      ARGS+=(--dyn-horizon)
    fi
  elif [[ "$DYN_HORIZON" == "0" || "$DYN_HORIZON" == "false" ]]; then
    if has_flag "--no-dyn-horizon"; then
      ARGS+=(--no-dyn-horizon)
    fi
  fi
fi

exec "$MOMETAL_BIN" serve "${ARGS[@]}" "$@"
