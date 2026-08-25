#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
PYTHONPATH=src python -m kf_v6.train \
  --data-root runs/human36m_parsed \
  --run-dir runs/kf_v6 \
  --epochs 100 \
  --batch-size 32 \
  --lr 3e-4 \
  --grad-clip 1.0 \
  --seq-len 96 \
  --hidden-dim 128 \
  --layers 1 \
  --spatial-layers 1 \
  --num-heads 4 \
  --num-slots 8 \
  --dt 1.0 \
  --dyn-acc-weight 0.25 \
  --w-rec 1.0 \
  --w-dyn 0.25 \
  --w-rate 2.0 \
  --w-place 0.15 \
  --w-dur 0.0 \
  --w-mkin 0.2 \
  --w-sparse 0.8 \
  --w-slot 0.1
