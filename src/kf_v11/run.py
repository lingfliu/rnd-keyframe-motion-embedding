"""Run kf_v11 detection and the same FK F on detected / even / random keys.

    PYTHONPATH=src python -m kf_v11.run --data-root runs/human36m_xyz --split val
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import numpy as np

from kf_v6.dataloader.load import detect_pose_representation
from kf_v8.labels import load_split_clips
from kf_v11.detect import extract_keys
from kf_v11.playback import METHODS, evaluate_controls


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="KFNetV11 leftover-FK detector.")
    p.add_argument("--data-root", type=str, default="runs/human36m_xyz")
    p.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    p.add_argument("--run-dir", type=str, default="runs/kf_v11")
    p.add_argument("--eps", type=float, default=80.0)
    p.add_argument("--min-gap", type=int, default=6)
    p.add_argument("--v-pin", type=float, default=20.0)
    p.add_argument("--v-release", type=float, default=34.0)
    p.add_argument("--omega-min", type=float, default=0.018)
    p.add_argument("--max-drivers", type=int, default=4)
    p.add_argument("--d-min", type=float, default=8.0)
    p.add_argument("--d-max", type=float, default=40.0)
    p.add_argument("--driver-scale", type=float, default=0.4)
    p.add_argument("--use-entropy", action="store_true", default=True)
    p.add_argument("--no-entropy", action="store_true")
    p.add_argument("--max-clips", type=int, default=0)
    return p.parse_args()


def extract_kwargs(args: argparse.Namespace) -> dict[str, object]:
    return {
        "eps": float(args.eps),
        "min_gap": int(args.min_gap),
        "v_pin": float(args.v_pin),
        "v_release": float(args.v_release),
        "omega_min": float(args.omega_min),
        "max_drivers": int(args.max_drivers),
        "d_min": float(args.d_min),
        "d_max": float(args.d_max),
        "driver_scale": float(args.driver_scale),
        "use_entropy": not bool(args.no_entropy),
    }


def _mean(xs: list[float]) -> float:
    return float(np.mean(xs)) if xs else 0.0


def evaluate_split(
    *,
    data_root: Path,
    split: str,
    extract_kw: dict[str, object],
    max_clips: int,
    role_net: object | None = None,
    device: str = "cpu",
) -> dict[str, object]:
    catalog = load_split_clips(data_root, split)
    if max_clips > 0:
        catalog = catalog[: int(max_clips)]
    reports: list[dict[str, object]] = []
    by_action: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    print(f"Clips: {len(catalog)} split={split}")
    for i, item in enumerate(catalog):
        x = np.asarray(item["pose"], dtype=np.float64)
        call_kw = dict(extract_kw)
        if role_net is not None:
            call_kw["role_net"] = role_net
            call_kw["device"] = device
        result = extract_keys(x, **call_kw)
        keys = np.asarray(result["keys"], dtype=np.int64)
        playback = evaluate_controls(x, keys=keys, detect_kw=call_kw, seed=2000 + i)
        durs = [
            float(d["d"])
            for e in (result.get("timeline") or [])
            for d in e.get("drivers") or []
            if int(d["t0"]) == int(e["t"])
        ]
        row = {
            "index": i,
            "action": item["action"],
            "subject": item["subject"],
            "source_name": item["source_name"],
            "n_frames": int(x.shape[0]),
            "keys": keys.tolist(),
            "n_keys": int(result["n_keys"]),
            "n_events": int(result["n_events"]),
            "n_support": int(result["n_support"]),
            "n_residual": int(result["n_residual"]),
            "n_driver_onset": int(result["n_driver_onset"]),
            "mean_d": float(np.mean(durs)) if durs else 0.0,
            "median_d": float(np.median(durs)) if durs else 0.0,
            "n_duration": int(len(durs)),
            "playback": playback["methods"],
            "events": result["events"],
        }
        reports.append(row)
        action = str(item["action"])
        for key in ("n_events", "n_support", "n_residual", "n_driver_onset", "mean_d"):
            by_action[action][key].append(float(row[key]))
        for method in METHODS:
            val = row["playback"][method]["driver_residual"]
            if val is not None:
                by_action[action][f"pb_{method}_driver"].append(float(val))
        if (i + 1) % 5 == 0 or i + 1 == len(catalog):
            print(f"  {split} {i + 1}/{len(catalog)}", flush=True)

    summary: dict[str, object] = {
        "split": split,
        "claim": (
            "leftover after unfinished-driver FK superposition; "
            "same F for v11 / even / random (v10 iter9 protocol)"
        ),
        "n_clips": len(reports),
        "detect": {k: v for k, v in extract_kw.items() if k not in {"role_net", "kin"}},
        "mean_n_keys": _mean([float(r["n_keys"]) for r in reports]),
        "mean_n_events": _mean([float(r["n_events"]) for r in reports]),
        "mean_n_support": _mean([float(r["n_support"]) for r in reports]),
        "mean_n_residual": _mean([float(r["n_residual"]) for r in reports]),
        "mean_n_driver_onset": _mean([float(r["n_driver_onset"]) for r in reports]),
        "mean_d": _mean([float(r["mean_d"]) for r in reports if r["n_duration"] > 0]),
        "median_d": float(
            np.median([float(r["median_d"]) for r in reports if r["n_duration"] > 0])
        )
        if any(r["n_duration"] > 0 for r in reports)
        else 0.0,
        "playback": {
            "claim": "same FK-superposition F for v11, even, random",
            "methods": {},
        },
        "by_action": {},
    }
    for method in METHODS:
        summary["playback"]["methods"][method] = {
            "driver_residual": _mean(
                [
                    float(r["playback"][method]["driver_residual"])
                    for r in reports
                    if r["playback"][method]["driver_residual"] is not None
                ]
            ),
            "n_keys": _mean([float(r["playback"][method]["n_keys"]) for r in reports]),
        }
    for action, buckets in sorted(by_action.items()):
        summary["by_action"][action] = {k: _mean(v) for k, v in buckets.items()}
        summary["by_action"][action]["n_clips"] = len(buckets["n_events"])
    return {"summary": summary, "reports": reports}


def _print_playback(playback: dict[str, object]) -> None:
    print(playback.get("claim", ""))
    print(f"{'method':<10} {'keys':>7} {'F res':>10}")
    methods = playback.get("methods") or {}
    for name in METHODS:
        row = methods[name]
        print(f"{name:<10} {row['n_keys']:7.1f} {row['driver_residual']:10.1f}")


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root).expanduser().resolve()
    run_dir = Path(args.run_dir).expanduser().resolve()
    extract_kw = extract_kwargs(args)
    if detect_pose_representation(data_root, args.split) != "xyz":
        print("Warning: expected xyz split")
    payload = evaluate_split(
        data_root=data_root,
        split=args.split,
        extract_kw=extract_kw,
        max_clips=int(args.max_clips),
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(
        json.dumps(payload["summary"], indent=2) + "\n", encoding="utf-8"
    )
    with (run_dir / "reports.jsonl").open("w", encoding="utf-8") as f:
        for row in payload["reports"]:
            f.write(json.dumps(row) + "\n")
    slim = {k: payload["summary"][k] for k in payload["summary"] if k not in {"by_action", "playback"}}
    print(json.dumps(slim, indent=2))
    _print_playback(payload["summary"]["playback"])
    print(f"Wrote {run_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
