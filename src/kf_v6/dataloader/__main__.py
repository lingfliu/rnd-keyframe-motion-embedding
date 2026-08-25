"""CLI for auditing and visualizing ``human36m_parsed`` splits.

    PYTHONPATH=src python -m kf_v6.dataloader \\
        --data-root runs/human36m_parsed \\
        --out-dir runs/kf_v6/data_audit
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from kf_v6.dataloader.from_videopose import write_xyz_splits
from kf_v6.dataloader.inspect import audit_parsed_split, write_audit
from kf_v6.dataloader.load import peek_consolidated
from kf_v6.dataloader.visualize import visualize_parsed_split


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Audit and visualize Human3.6M split npz files used by KFNetV6."
    )
    p.add_argument("--data-root", type=str, default="runs/human36m_parsed")
    p.add_argument("--out-dir", type=str, default="runs/kf_v6/data_audit")
    p.add_argument(
        "--splits",
        type=str,
        default="train,val,test",
        help="Comma-separated splits to audit. Visualization runs on --viz-split.",
    )
    p.add_argument("--viz-split", type=str, default="val")
    p.add_argument(
        "--indices",
        type=str,
        default="",
        help="Optional comma-separated sequence indices to visualize. "
        "Default val set: 0,16,18,24,28 (Directions/Sitting/SittingDown/WalkingDog/Walking).",
    )
    p.add_argument(
        "--from-videopose",
        type=str,
        default=None,
        help="VideoPose3D/HyperDiff data_3d_h36m.npz (or parent dir). "
        "Writes xyz splits into --data-root then continues with audit/viz.",
    )
    p.add_argument(
        "--source",
        type=str,
        default=None,
        help="Optional consolidated npz/dir to peek (does not rewrite splits).",
    )
    p.add_argument("--skip-viz", action="store_true")
    p.add_argument("--skip-audit", action="store_true")
    return p


def _parse_indices(raw: str) -> list[int] | None:
    text = raw.strip()
    if not text:
        return None
    return [int(p) for p in text.split(",") if p.strip()]


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_root)

    if args.from_videopose:
        summary = write_xyz_splits(args.from_videopose, data_root)
        peek_path = out_dir / "videopose_import.json"
        peek_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"wrote {peek_path}")
        print(json.dumps(summary, indent=2))
    if args.source:
        peek = peek_consolidated(args.source)
        peek_path = out_dir / "consolidated_peek.json"
        peek_path.write_text(json.dumps(peek, indent=2), encoding="utf-8")
        print(f"wrote {peek_path}")
        print(json.dumps(peek, indent=2))

    reports: dict[str, object] = {}
    if not args.skip_audit:
        for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
            split_path = data_root / f"{split}.npz"
            if not split_path.exists():
                print(f"skip missing {split_path}")
                continue
            print(f"auditing {split_path}")
            report = audit_parsed_split(data_root, split)
            reports[split] = report
            dest = write_audit(report, out_dir / f"{split}_audit.json")
            print(f"wrote {dest}")
            for line in report["findings"]:
                print(f"  - {line}")

        summary_path = out_dir / "audit_summary.json"
        summary_path.write_text(
            json.dumps(
                {
                    split: {
                        "n_sequences": r["n_sequences"],
                        "n_frames": r["n_frames"],
                        "representation": r["representation"],
                        "unique_subjects": r["unique_subjects"],
                        "unique_actions": r["unique_actions"],
                        "bone_length_cv": r["bone_length_cv"],
                        "findings": r["findings"],
                    }
                    for split, r in reports.items()
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"wrote {summary_path}")

    if not args.skip_viz:
        print(f"visualizing split={args.viz_split}")
        written = visualize_parsed_split(
            data_root,
            args.viz_split,
            out_dir,
            indices=_parse_indices(args.indices),
        )
        for path in written:
            print(f"  {path}")
        print(f"{len(written)} files under {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
