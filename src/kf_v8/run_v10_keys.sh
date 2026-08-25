#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
PYTHONPATH=src python -m kf_v8.run_v10_keys \
  --data-root runs/human36m_xyz \
  --split val \
  --run-dir runs/kf_v8_1s_iter9keys \
  --encoder runs/kf_v10/iter6/encoder_best.pt \
  --seq-len 76 \
  --prefix-len 64 \
  --horizons 12 \
  --anchor-end 2 \
  --max-keys 16 \
  --min-gap 6 \
  --rel-thresh 0.25 \
  --energy-floor 16.0 \
  --raw-floor 1.0 \
  --min-energy 10.0 \
  --energy-tail 8 \
  --fade-energy 120.0 \
  --fade-tau 8.0 \
  --recency 24.0 \
  --joint-weight hop_inv \
  --vel-lengthscale 16.0 \
  --v10-eps 80.0 \
  --v10-min-gap 6 \
  --num-plots 8 \
  --device cpu
