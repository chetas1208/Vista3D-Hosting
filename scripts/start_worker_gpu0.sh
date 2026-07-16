#!/usr/bin/env bash
# Start the GPU 0 worker (pinned via CUDA_VISIBLE_DEVICES).
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=0
echo "Starting VISTA-3D worker on GPU 0"
exec python -m backend.worker --gpu 0
