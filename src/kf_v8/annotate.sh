#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
PYTHONPATH=src python -m kf_v8.annotate \
  --data-root runs/human36m_xyz \
  --split val \
  --store runs/kf_v8_labels/labels.json \
  "$@"
