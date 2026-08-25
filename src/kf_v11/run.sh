#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=src
python -u -m kf_v11.run --data-root runs/human36m_xyz --split val --run-dir runs/kf_v11 "$@"
