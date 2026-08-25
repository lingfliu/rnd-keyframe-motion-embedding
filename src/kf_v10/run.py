"""Run role-aware bounded-drive detection on Human3.6M xyz clips.

    PYTHONPATH=src python -m kf_v10.run --data-root runs/human36m_xyz --split val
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
from kf_v10.detect import extract_keys
from kf_v10.playback import METHODS, evaluate_controls
from kf_v9.effectors import L_HAND, R_FOOT, R_HAND, L_FOOT

PLOT_ACTIONS = (
    "Walking",
    "WalkTogether",
    "WalkingDog",
    "SittingDown",
    "Sitting",
    "Phoning",
    "Eating",
    "Waiting",
    "Directions",
    "Greeting",
    "Purchases",
    "Smoking",
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="KFNetV10 role-aware bounded-drive detector.")
    p.add_argument("--data-root", type=str, default="runs/human36m_xyz")
    p.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    p.add_argument("--splits", type=str, default=None)
    p.add_argument("--run-dir", type=str, default="runs/kf_v10")
    p.add_argument("--anchor-end", type=int, default=2)
    p.add_argument("--eps", type=float, default=80.0)
    p.add_argument("--min-gap", type=int, default=6)
    p.add_argument("--v-pin", type=float, default=20.0)
    p.add_argument("--v-release", type=float, default=34.0)
    p.add_argument("--omega-min", type=float, default=0.018)
    p.add_argument("--max-drivers", type=int, default=4)
    p.add_argument("--driver-scale", type=float, default=0.4)
    p.add_argument("--d-min", type=float, default=8.0)
    p.add_argument("--d-max", type=float, default=40.0)
    p.add_argument("--num-plots", type=int, default=8)
    p.add_argument("--max-clips", type=int, default=0)
    p.add_argument("--encoder", type=str, default="")
    return p.parse_args()


def _split_list(args: argparse.Namespace) -> list[str]:
    raw = getattr(args, "splits", None)
    if raw:
        text = str(raw).strip().lower()
        if text == "all":
            return ["train", "val", "test"]
        names = [s.strip() for s in text.split(",") if s.strip()]
        bad = [s for s in names if s not in {"train", "val", "test"}]
        if bad:
            raise ValueError(f"unknown splits {bad}")
        return names
    return [str(args.split)]


def extract_kwargs(args: argparse.Namespace) -> dict[str, object]:
    return {
        "anchor_end": int(args.anchor_end),
        "eps": float(args.eps),
        "min_gap": int(args.min_gap),
        "v_pin": float(args.v_pin),
        "v_release": float(args.v_release),
        "omega_min": float(args.omega_min),
        "max_drivers": int(args.max_drivers),
        "d_min": float(args.d_min),
        "d_max": float(args.d_max),
        "driver_scale": float(args.driver_scale),
    }


def _mean(xs: list[float]) -> float:
    return float(np.mean(xs)) if xs else 0.0


def evaluate_split(
    *,
    data_root: Path,
    split: str,
    extract_kw: dict[str, object],
    num_plots: int,
    max_clips: int,
    encoder: object | None = None,
    device: str = "cpu",
) -> dict[str, object]:
    catalog = load_split_clips(data_root, split)
    if max_clips > 0:
        catalog = catalog[: int(max_clips)]
    reports: list[dict[str, object]] = []
    by_stem: dict[str, dict[str, object]] = {}
    by_action: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    print(f"Clips: {len(catalog)} split={split}")
    for i, item in enumerate(catalog):
        x = np.asarray(item["pose"], dtype=np.float64)
        result = extract_keys(x, encoder=encoder, device=device, **extract_kw)
        keys = np.asarray(result["keys"], dtype=np.int64)
        lower = np.asarray(result["keys_lower"], dtype=np.int64)
        upper = np.asarray(result["keys_upper"], dtype=np.int64)
        playback = evaluate_controls(
            x,
            keys=keys,
            detect_kw=extract_kw,
            anchor_end=int(extract_kw["anchor_end"]),
            seed=2000 + i,
            encoder=encoder,
            device=device,
        )
        rec = {
            "index": i,
            "action": item["action"],
            "subject": item["subject"],
            "source_name": item["source_name"],
            "n_frames": int(x.shape[0]),
            "keys": keys.tolist(),
            "event_times": np.asarray(result["event_times"]).tolist(),
            "keys_lower": lower.tolist(),
            "keys_upper": upper.tolist(),
            "n_keys": int(result["n_keys"]),
            "n_events": int(result["n_events"]),
            "n_lower": int(result["n_lower"]),
            "n_upper": int(result["n_upper"]),
            "n_residual": int(result.get("n_residual", 0)),
            "n_role": int(result.get("n_role", 0)),
            "mean_d_lower": float(result["mean_d_lower"]),
            "mean_d_upper": float(result["mean_d_upper"]),
            "mean_n_c": float(result.get("mean_n_c", 0)),
            "mean_n_d": float(result.get("mean_n_d", 0)),
            "frac_spine_driver": float(result.get("frac_spine_driver", 0)),
            "frac_hand_constraint": float(result.get("frac_hand_constraint", 0)),
            "playback": playback["methods"],
            "events": result["events"],
        }
        reports.append(rec)
        action = str(item["action"])
        for key in (
            "n_events",
            "n_lower",
            "n_upper",
            "n_residual",
            "n_role",
            "mean_d_lower",
            "mean_d_upper",
            "mean_n_c",
            "mean_n_d",
            "frac_spine_driver",
            "frac_hand_constraint",
        ):
            by_action[action][key].append(float(rec[key]))
        for method in METHODS:
            row = playback["methods"][method]
            if row["driver_residual"] is not None:
                by_action[action][f"pb_{method}_driver"].append(float(row["driver_residual"]))
        stem = action.split(" ")[0]
        if stem in PLOT_ACTIONS and stem not in by_stem:
            by_stem[stem] = {**rec, "pose": x}
        if (i + 1) % 10 == 0 or i + 1 == len(catalog):
            print(f"  {split} {i + 1}/{len(catalog)}", flush=True)

    summary: dict[str, object] = {
        "split": split,
        "claim": "C/D/S roles; pin+impulse F; backward residual or constraint-set change",
        "n_clips": len(reports),
        "detect": extract_kw,
        "mean_n_events": _mean([float(r["n_events"]) for r in reports]),
        "median_n_events": float(np.median([r["n_events"] for r in reports])) if reports else 0.0,
        "mean_n_lower": _mean([float(r["n_lower"]) for r in reports]),
        "mean_n_upper": _mean([float(r["n_upper"]) for r in reports]),
        "mean_n_residual": _mean([float(r["n_residual"]) for r in reports]),
        "mean_n_role": _mean([float(r["n_role"]) for r in reports]),
        "mean_d_lower": _mean([float(r["mean_d_lower"]) for r in reports]),
        "mean_d_upper": _mean([float(r["mean_d_upper"]) for r in reports]),
        "mean_n_c": _mean([float(r["mean_n_c"]) for r in reports]),
        "mean_n_d": _mean([float(r["mean_n_d"]) for r in reports]),
        "mean_frac_spine_driver": _mean([float(r["frac_spine_driver"]) for r in reports]),
        "mean_frac_hand_constraint": _mean([float(r["frac_hand_constraint"]) for r in reports]),
        "playback": {
            "claim": "same role-aware F for v10, even, random; C∪D only",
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
        row = {
            "n_clips": len(buckets["n_events"]),
            "mean_n_events": _mean(buckets["n_events"]),
            "mean_n_lower": _mean(buckets["n_lower"]),
            "mean_n_upper": _mean(buckets["n_upper"]),
            "mean_n_residual": _mean(buckets["n_residual"]),
            "mean_n_role": _mean(buckets["n_role"]),
            "mean_n_c": _mean(buckets["mean_n_c"]),
            "mean_n_d": _mean(buckets["mean_n_d"]),
            "frac_spine_driver": _mean(buckets["frac_spine_driver"]),
            "frac_hand_constraint": _mean(buckets["frac_hand_constraint"]),
            "playback_v10_driver": _mean(buckets["pb_v10_driver"]),
            "playback_even_driver": _mean(buckets["pb_even_driver"]),
        }
        summary["by_action"][action] = row
    examples = [by_stem[name] for name in PLOT_ACTIONS if name in by_stem][: int(num_plots)]
    return {"summary": summary, "reports": reports, "examples": examples}


def _print_playback(playback: dict[str, object]) -> None:
    print(playback.get("claim", ""))
    print(f"{'method':<10} {'keys':>7} {'C∪D res':>10}")
    methods = playback.get("methods") or {}
    for name in METHODS:
        row = methods[name]
        print(f"{name:<10} {row['n_keys']:7.1f} {row['driver_residual']:10.1f}")


def _plot_examples(out_dir: Path, examples: list[dict[str, object]]) -> None:
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    for i, ex in enumerate(examples):
        x = np.asarray(ex["pose"], dtype=np.float64)
        t = np.arange(x.shape[0])
        lower = np.asarray(ex["keys_lower"], dtype=np.int64)
        upper = np.asarray(ex["keys_upper"], dtype=np.int64)
        all_k = np.asarray(ex["keys"], dtype=np.int64)
        fig, axes = plt.subplots(2, 1, figsize=(9.5, 5.6), sharex=True)
        axes[0].plot(t, x[:, R_FOOT, 2], color="#dc2626", lw=1.0, label="r foot Z")
        axes[0].plot(t, x[:, L_FOOT, 2], color="#2563eb", lw=1.0, label="l foot Z")
        if all_k.size:
            axes[0].scatter(all_k, x[all_k, R_FOOT, 2], c="#111827", s=14, zorder=3, label="keys")
        axes[0].set_ylabel("mm")
        axes[0].set_title(f"{ex['action']}  S{ex['subject']}  events={ex['n_events']}")
        axes[0].legend(loc="upper right", fontsize=8)
        ls = np.linalg.norm(np.diff(x[:, L_HAND], axis=0, prepend=x[:1, L_HAND]), axis=-1)
        rs = np.linalg.norm(np.diff(x[:, R_HAND], axis=0, prepend=x[:1, R_HAND]), axis=-1)
        axes[1].plot(t, ls, color="#059669", lw=1.0, label="l wrist speed")
        axes[1].plot(t, rs, color="#d97706", lw=1.0, label="r wrist speed")
        mark = upper if upper.size else all_k
        if mark.size:
            yu = 0.5 * (ls[np.clip(mark, 0, t.size - 1)] + rs[np.clip(mark, 0, t.size - 1)])
            axes[1].scatter(mark, yu, c="#7c3aed", s=14, zorder=3, label="upper/all keys")
        axes[1].set_ylabel("mm / frame")
        axes[1].set_xlabel("frame")
        axes[1].legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / f"example_{i:02d}.png", dpi=120)
        plt.close(fig)


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root).expanduser().resolve()
    run_dir = Path(args.run_dir).expanduser().resolve()
    splits = _split_list(args)
    extract_kw = extract_kwargs(args)
    encoder = None
    device = "cpu"
    if str(args.encoder).strip():
        from kf_v10.encode import load_encoder
        from kf_v10.train import resolve_device

        device = resolve_device("auto")
        encoder = load_encoder(args.encoder, device=device)
        print(f"loaded encoder {args.encoder} device={device}")
    if detect_pose_representation(data_root, splits[0]) != "xyz":
        print("Warning: expected xyz split")

    combined: dict[str, object] = {"splits": {}}
    for split in splits:
        out = run_dir if len(splits) == 1 else run_dir / split
        payload = evaluate_split(
            data_root=data_root,
            split=split,
            extract_kw=extract_kw,
            encoder=encoder,
            device=device,
            num_plots=int(args.num_plots),
            max_clips=int(args.max_clips),
        )
        out.mkdir(parents=True, exist_ok=True)
        _plot_examples(out / "plots", payload["examples"])
        (out / "metrics.json").write_text(
            json.dumps(payload["summary"], indent=2) + "\n", encoding="utf-8"
        )
        with (out / "reports.jsonl").open("w", encoding="utf-8") as f:
            for row in payload["reports"]:
                f.write(json.dumps(row) + "\n")
        combined["splits"][split] = payload["summary"]
        slim = {k: payload["summary"][k] for k in payload["summary"] if k not in {"by_action", "playback"}}
        print(json.dumps(slim, indent=2))
        _print_playback(payload["summary"]["playback"])
        print(json.dumps(payload["summary"]["by_action"], indent=2))
        print(f"Wrote {out / 'metrics.json'}")
    if len(splits) > 1:
        (run_dir / "metrics.json").write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
