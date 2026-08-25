#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
PYTHONPATH=src python -m kf_v10.view \
  --data-root runs/human36m_xyz \
  --split val \
  --run-dir runs/kf_v10/iter9 \
  "$@"
