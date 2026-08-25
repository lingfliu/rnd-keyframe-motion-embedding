#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
PYTHONPATH=src python -m kf_v7.run \
  --data-root runs/human36m_xyz \
  --split val \
  --run-dir runs/kf_v7_event \
  --pool events \
  --joint-weight hop_inv \
  --interp gp \
  --gp-lengthscale 12.0 \
  --seq-len 96 \
  --max-keys 16 \
  --rel-tol 0.02 \
  --num-plots 8
