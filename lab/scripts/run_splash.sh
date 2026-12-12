#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SPLASH_DIR="$ROOT/vendor/splash/splash-1.8.0-arm64-macos26"
export PYTHONPATH="$SPLASH_DIR${PYTHONPATH:+:$PYTHONPATH}"
exec "$SPLASH_DIR/python/bin/python3" -m install.launcher "$@"
