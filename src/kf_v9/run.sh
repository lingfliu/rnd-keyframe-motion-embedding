#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
PYTHONPATH=src python -m kf_v9.run \
  --data-root runs/human36m_xyz \
  --split val \
  --run-dir runs/kf_v9 \
  --anchor-end 2 \
  --support-hold 3 \
  --role-hold 3 \
  --min-gap-lower 5 \
  --min-gap-upper 8 \
  --min-turn-deg 40 \
  --min-free-speed 16 \
  --min-swing 90 \
  --pin-tol 45 \
  --free-tol 80 \
  --num-plots 8
