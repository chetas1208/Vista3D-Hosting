#!/usr/bin/env bash
# Download the official MONAI VISTA-3D bundle (network + configs + scripts + weights).
#
# Usage:
#   bash scripts/download_model.sh [MODEL_ROOT]
#
# MODEL_ROOT defaults to the MODEL_ROOT env var, or /models/vista3d.
# The bundle is downloaded so that <parent>/vista3d/ matches MODEL_ROOT.
set -euo pipefail

MODEL_ROOT="${1:-${MODEL_ROOT:-/models/vista3d}}"
PARENT_DIR="$(dirname "${MODEL_ROOT}")"
mkdir -p "${PARENT_DIR}"

echo "Downloading MONAI VISTA-3D bundle to ${PARENT_DIR}/vista3d ..."
python -m monai.bundle download "vista3d" --bundle_dir "${PARENT_DIR}"

echo
echo "Verifying expected files under ${MODEL_ROOT}:"
ok=1
for f in configs/inference.json configs/metadata.json scripts/inferer.py scripts/evaluator.py models/model.pt; do
  if [ -f "${MODEL_ROOT}/${f}" ]; then
    echo "  OK   ${f}"
  else
    echo "  MISS ${f}"
    ok=0
  fi
done

echo
if [ "${ok}" -eq 1 ]; then
  echo "Done. Set MODEL_ROOT=${MODEL_ROOT} in your .env."
else
  echo "Some files are missing. If the bundle landed elsewhere, set MODEL_ROOT to its path."
fi
