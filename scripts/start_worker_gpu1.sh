#!/usr/bin/env bash
# Start the GPU 1 worker (pinned via CUDA_VISIBLE_DEVICES).
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1
echo "Starting VISTA-3D worker on GPU 1"
exec python -m backend.worker --gpu 1
