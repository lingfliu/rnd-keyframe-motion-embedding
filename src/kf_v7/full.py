"""Detect + audit on train, val, and test; overlay entropy curves.

    PYTHONPATH=src python -m kf_v7.full --data-root runs/human36m_xyz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from kf_v7 import audit as audit_mod
from kf_v7 import run as run_mod


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    p = argparse.ArgumentParser(description="Run v7 on train/val/test and overlay entropy curves.")
    p.add_argument("--run-dir", type=str, default="runs/kf_v7_event/full")
    p.add_argument("--skip-audit", action="store_true")
    args, rest = p.parse_known_args()
    return args, rest


def _drop_flags(argv: list[str], names: set[str]) -> list[str]:
    out: list[str] = []
    skip = 0
    for i, tok in enumerate(argv):
        if skip:
            skip -= 1
            continue
        key = tok.split("=")[0]
        if key in names:
            if "=" not in tok and i + 1 < len(argv) and not argv[i + 1].startswith("-"):
                skip = 1
            continue
        out.append(tok)
    return out


def _call(main_fn, argv: list[str]) -> None:
    old = sys.argv
    try:
        sys.argv = argv
        main_fn()
    finally:
        sys.argv = old


def main() -> None:
    args, rest = parse_args()
    run_dir = Path(args.run_dir).expanduser().resolve()
    rest = _drop_flags(rest, {"--split", "--splits", "--run-dir", "--out-dir"})
    _call(
        run_mod.main,
        ["kf_v7.run", "--splits", "all", "--run-dir", str(run_dir), *rest],
    )
    if not args.skip_audit:
        audit_rest = _drop_flags(
            rest,
            {
                "--num-plots",
                "--compare-events",
                "--no-compare-events",
                "--event-delta",
            },
        )
        for split in ("train", "val", "test"):
            _call(
                audit_mod.main,
                [
                    "kf_v7.audit",
                    "--split",
                    split,
                    "--out-dir",
                    str(run_dir / split / "audit"),
                    *audit_rest,
                ],
            )
    overlay = run_dir / "plots" / "entropy_vs_iter.png"
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    print(json.dumps({"n_windows": metrics.get("n_windows"), "splits": {
        k: {kk: vv for kk, vv in row.items() if kk not in {"key_count_hist"}}
        for k, row in metrics.get("splits", {}).items()
    }, "entropy_overlay": str(overlay)}, indent=2))


if __name__ == "__main__":
    main()
