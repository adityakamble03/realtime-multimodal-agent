#!/bin/sh
# First start: fetch models into the /data volume (idempotent), optionally the
# scripted-simulation media for the browser demo, then run the server.
set -e
if [ "${RTMA_SKIP_DOWNLOAD:-0}" != "1" ]; then
  ARGS="${RTMA_DOWNLOAD_ARGS:-}"
  [ "${RTMA_LLM_BACKEND:-hf}" = "hf" ] || ARGS="$ARGS --no-vlm"
  [ "${RTMA_SIM_MEDIA:-0}" = "1" ] && ARGS="$ARGS --bench"
  python scripts/download_models.py $ARGS
fi
if [ "${RTMA_SIM_MEDIA:-0}" = "1" ]; then
  python -m bench.synth   # scenes + user utterances for the "scripted simulation" mode
fi
exec "$@"
