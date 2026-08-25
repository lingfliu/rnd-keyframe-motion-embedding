#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=src
export PYTORCH_ENABLE_MPS_FALLBACK=1
python -u -m kf_v11.overnight \
  --data-root runs/human36m_xyz \
  --run-dir runs/kf_v11/role_net \
  --max-rounds 3 \
  --epochs 8 \
  --device gpu \
  "$@"
