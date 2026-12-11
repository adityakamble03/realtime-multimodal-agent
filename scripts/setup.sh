#!/usr/bin/env bash
# One-shot setup on Linux / WSL / macOS (CPU-only there). Creates a Python 3.12
# venv, installs pinned dependencies, downloads models, generates benchmark
# media and runs the tests.
#
#   bash scripts/setup.sh            # everything
#   bash scripts/setup.sh --no-bench # runtime only
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
DATA="${RTMA_DATA_DIR:-$HOME/.rtma}"
VENV="$DATA/venv"
PY="$VENV/bin/python"
mkdir -p "$DATA"
if [ ! -x "$PY" ]; then
  if command -v uv >/dev/null; then uv venv --python 3.12 "$VENV" && uv pip install --python "$PY" pip
  else python3.12 -m venv "$VENV"; fi
fi
cd "$REPO"
"$PY" -m pip install --upgrade pip
"$PY" -m pip install -r requirements.txt -r requirements-dev.txt
if [ "${1:-}" = "--no-bench" ]; then
  "$PY" scripts/download_models.py
else
  "$PY" scripts/download_models.py --bench
  "$PY" -m bench.synth
fi
"$PY" -m pytest -q
echo
echo "Ready. Start the agent:  $PY -m rtma   then open http://127.0.0.1:8765"
