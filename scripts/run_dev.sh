#!/usr/bin/env bash
# Dev convenience: start the API + one worker per GPU (and optionally the
# frontend) in one terminal. Ctrl-C tears everything down.
#
# Usage:
#   bash scripts/run_dev.sh            # API + 2 workers
#   WITH_FRONTEND=1 bash scripts/run_dev.sh
set -euo pipefail
cd "$(dirname "$0")/.."

NUM_GPUS="${NUM_GPUS:-2}"
HOST="${APP_HOST:-0.0.0.0}"
PORT="${APP_PORT:-8000}"

pids=()
cleanup() { echo "Stopping..."; for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT INT TERM

echo "Starting API on ${HOST}:${PORT}"
uvicorn backend.main:app --host "${HOST}" --port "${PORT}" &
pids+=($!)

for ((g=0; g<NUM_GPUS; g++)); do
  echo "Starting worker on GPU ${g}"
  CUDA_VISIBLE_DEVICES="${g}" python -m backend.worker --gpu "${g}" &
  pids+=($!)
done

if [ "${WITH_FRONTEND:-0}" = "1" ]; then
  echo "Starting frontend dev server"
  ( cd frontend && npm run dev ) &
  pids+=($!)
fi

wait
