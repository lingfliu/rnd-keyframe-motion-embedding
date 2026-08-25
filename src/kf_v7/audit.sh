#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
PYTHONPATH=src python -m kf_v7.audit \
  --data-root runs/human36m_xyz \
  --split val \
  --out-dir runs/kf_v7_event/audit \
  --pool events \
  --joint-weight hop_inv \
  --interp gp \
  --gp-lengthscale 12.0 \
  --seq-len 96 \
  --max-keys 16 \
  --rel-tol 0.02 \
  --hit-delta 4.0 \
  --vis-per-action 2
