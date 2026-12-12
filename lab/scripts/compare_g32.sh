#!/usr/bin/env bash
set -euo pipefail

: "${EARLY_BIN:?Set EARLY_BIN to a Release build of 6b9c807}"
: "${CURRENT_BIN:?Set CURRENT_BIN to a Release build of e266268 or later}"
: "${MODEL_DIR:?Set MODEL_DIR to the Donedynamics g32 checkpoint}"
: "${DRAFT_DIR:?Set DRAFT_DIR to the incoai DFlash2 checkpoint}"
out=${1:-comparison}
mkdir -p "$out"
for run in 1 2 3; do
  for mode in raw draft; do
    for build in early matched default; do
      bin="$CURRENT_BIN"
      options=()
      case "$build" in
        early) bin="$EARLY_BIN" ;;
        matched) options+=(--hc-bits 16) ;;
      esac
      if [[ $mode == raw ]]; then
        options+=(--no-dflash --mtp off --no-pld)
      else
        options+=(--dflash "$DRAFT_DIR")
      fi
      log="$out/${build}_${mode}_$run.log"
      "$bin" bench --model "$MODEL_DIR" --ane-models off --kv-bits 8 \
        --prompt-tokens 512 --gen-tokens 512 "${options[@]}" >"$log" 2>&1 || { cat "$log"; exit 1; }
      echo "$log"
      grep 'Decode:' "$log"
    done
  done
done
