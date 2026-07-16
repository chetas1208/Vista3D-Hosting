#!/usr/bin/env bash
# Start the FastAPI server. Reads APP_HOST/APP_PORT from the environment/.env.
set -euo pipefail
cd "$(dirname "$0")/.."

HOST="${APP_HOST:-0.0.0.0}"
PORT="${APP_PORT:-8000}"

echo "Starting VISTA-3D API on ${HOST}:${PORT}"
exec uvicorn backend.main:app --host "${HOST}" --port "${PORT}"
