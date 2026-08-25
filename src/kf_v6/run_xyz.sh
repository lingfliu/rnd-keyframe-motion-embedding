#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
PYTHONPATH=src python -m kf_v6.train \
  --data-root runs/human36m_xyz \
  --from-videopose "${1:-$HOME/data/human36m_hyperdiff}" \
  --run-dir runs/kf_v6_xyz_v11 \
  --epochs 20 \
  --batch-size 32 \
  --lr 3e-4 \
  --grad-clip 1.0 \
  --seq-len 96 \
  --hidden-dim 128 \
  --layers 1 \
  --spatial-layers 1 \
  --num-heads 4 \
  --num-slots 8 \
  --slot-tau 0.50 \
  --slot-min-gap 12 \
  --slot-edge-margin 12 \
  --match-delta 8 \
  --lambda-fp 1.0 \
  --lambda-fn 1.0 \
  --max-event-peaks 12 \
  --event-edge 4 \
  --event-peak-gap 8 \
  --nearest-tau 1.0 \
  --dt 1.0 \
  --intensity-ref 3000 \
  --rec-ref 50 \
  --endpoint-floor 0.05 \
  --interp-min-gap 12 \
  --copy-tau 0.08 \
  --dyn-acc-weight 0.25 \
  --detach-slot-recon \
  --checkpoint-metric event_f1 \
  --w-rec 0.0 \
  --w-dyn 0.0 \
  --w-rate 0.0 \
  --w-place 0.0 \
  --w-dur 0.0 \
  --w-mkin 0.0 \
  --w-sparse 0.0 \
  --w-slot 1.0 \
  --w-bias 0.05
