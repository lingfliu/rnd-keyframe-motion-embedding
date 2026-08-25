"""Run FK-dynamics keyframe detection on full Human3.6M xyz clips.

    PYTHONPATH=src python -m kf_v9.run --data-root runs/human36m_xyz --split val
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
from kf_v9.detect import extract_keys
from kf_v9.effectors import ALL, INDEX, L_FOOT, L_HAND, R_FOOT, R_HAND, ground_height
from kf_v9.gate import follow_errors
from kf_v9.playback import METHODS, evaluate_controls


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
    p = argparse.ArgumentParser(description="KFNetV9 FK-dynamics keyframe detector.")
    p.add_argument("--data-root", type=str, default="runs/human36m_xyz")
    p.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    p.add_argument("--splits", type=str, default=None, help="Comma list or 'all'.")
    p.add_argument("--run-dir", type=str, default="runs/kf_v9")
    p.add_argument("--anchor-end", type=int, default=2)
    p.add_argument("--support-hold", type=int, default=3)
    p.add_argument("--role-hold", type=int, default=3)
    p.add_argument("--min-gap-lower", type=int, default=5)
    p.add_argument("--min-gap-upper", type=int, default=8)
    p.add_argument("--min-turn-deg", type=float, default=40.0)
    p.add_argument("--min-free-speed", type=float, default=16.0)
    p.add_argument("--min-swing", type=float, default=90.0)
    p.add_argument("--pin-tol", type=float, default=45.0)
    p.add_argument("--free-tol", type=float, default=80.0)
    p.add_argument("--num-plots", type=int, default=8)
    p.add_argument("--max-clips", type=int, default=0)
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
        "support_hold": int(args.support_hold),
        "role_hold": int(args.role_hold),
        "min_gap_lower": int(args.min_gap_lower),
        "min_gap_upper": int(args.min_gap_upper),
        "min_turn_deg": float(args.min_turn_deg),
        "min_free_speed": float(args.min_free_speed),
        "min_swing": float(args.min_swing),
        "pin_tol": float(args.pin_tol),
        "free_tol": float(args.free_tol),
    }


def _mean(xs: list[float]) -> float:
    return float(np.mean(xs)) if xs else 0.0


def _upper_lower_offset(lower: np.ndarray, upper: np.ndarray) -> float | None:
    if lower.size == 0 or upper.size == 0:
        return None
    diffs = [float(np.min(np.abs(lower.astype(np.int64) - int(u)))) for u in upper.tolist()]
    return float(np.median(diffs))


def _high_foot_contacts(events: list[dict[str, object]], x: np.ndarray, *, margin: float = 80.0) -> int:
    """Support-on of a foot that is still high — a false contact."""
    floor = ground_height(x)
    n = 0
    for ev in events:
        if ev.get("type") != "support" or ev.get("part") not in ("lower", "both"):
            continue
        t = int(ev["t"])
        for name in ev.get("entering", ev.get("effectors", [])):
            if not str(name).endswith("foot"):
                continue
            if float(x[t, INDEX[str(name)], 2]) > floor + float(margin):
                n += 1
    return n


def evaluate_split(
    *,
    data_root: Path,
    split: str,
    extract_kw: dict[str, object],
    num_plots: int,
    max_clips: int,
) -> dict[str, object]:
    catalog = load_split_clips(data_root, split)
    if max_clips > 0:
        catalog = catalog[: int(max_clips)]
    reports: list[dict[str, object]] = []
    examples: list[dict[str, object]] = []
    by_stem: dict[str, dict[str, object]] = {}
    by_action: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    pin_tol = float(extract_kw["pin_tol"])
    free_tol = float(extract_kw["free_tol"])
    print(f"Clips: {len(catalog)} split={split}")
    for i, item in enumerate(catalog):
        x = np.asarray(item["pose"], dtype=np.float64)
        result = extract_keys(x, **extract_kw)
        lower = np.asarray(result["keys_lower"], dtype=np.int64)
        upper = np.asarray(result["keys_upper"], dtype=np.int64)
        t_end = int(x.shape[0] - 1)
        anchor = np.asarray([2, t_end], dtype=np.int64)
        lower_line = np.unique(np.concatenate([anchor, lower]))
        upper_line = np.unique(np.concatenate([anchor, upper]))
        low_follow = follow_errors(
            x, lower_line, result["support"], result["hand_roles"], "lower",
            pin_tol=pin_tol, free_tol=free_tol,
        )
        if upper.size:
            up_follow = follow_errors(
                x, upper_line, result["support"], result["hand_roles"], "upper",
                pin_tol=pin_tol, free_tol=free_tol, pinned_only=True,
            )
        else:
            up_follow = {"mean": None, "max": None, "frac_explained": None, "n_intervals": 0.0}
        playback = evaluate_controls(
            x,
            keys=np.asarray(result["keys"], dtype=np.int64),
            keys_lower=lower,
            keys_upper=upper,
            support=result["support"],
            roles=result["hand_roles"],
            n_events=int(len(result["events"])),
            anchor_end=int(extract_kw["anchor_end"]),
            seed=1000 + i,
        )
        offset = _upper_lower_offset(lower, upper)
        high_foot = _high_foot_contacts(result["events"], x)
        rec = {
            "index": i,
            "action": item["action"],
            "subject": item["subject"],
            "source_name": item["source_name"],
            "n_frames": int(x.shape[0]),
            "keys": np.asarray(result["keys"]).tolist(),
            "event_times": np.asarray(result["event_times"]).tolist(),
            "keys_lower": lower.tolist(),
            "keys_upper": upper.tolist(),
            "n_keys": int(result["n_keys"]),
            "n_events": int(len(result["events"])),
            "n_lower": int(result["n_lower"]),
            "n_upper": int(result["n_upper"]),
            "n_support": int(result["n_support"]),
            "n_knee": int(result["n_knee"]),
            "n_hand_object": int(result["n_hand_object"]),
            "n_inflect": int(result["n_inflect"]),
            "frac_lower_support": (
                1.0
                if result["n_lower"] == 0
                else float(
                    sum(1 for e in result["events"] if e["type"] == "support" and e["part"] == "lower")
                    / max(result["n_lower"], 1)
                )
            ),
            "n_high_foot_contact": int(high_foot),
            "upper_lower_offset": offset,
            "follow_lower_mean": low_follow["mean"],
            "follow_lower_max": low_follow["max"],
            "follow_lower_frac": low_follow["frac_explained"],
            "follow_upper_mean": up_follow["mean"],
            "follow_upper_max": up_follow["max"],
            "follow_upper_frac": up_follow["frac_explained"],
            "playback": playback["methods"],
            "events": [
                {
                    "t": int(e["t"]),
                    "type": e["type"],
                    "part": e["part"],
                    "effectors": list(e.get("effectors", [])),
                }
                for e in result["events"]
            ],
        }
        reports.append(rec)
        action = str(item["action"])
        for key in (
            "n_events",
            "n_lower",
            "n_upper",
            "n_support",
            "n_knee",
            "n_hand_object",
            "n_inflect",
            "follow_lower_mean",
        ):
            by_action[action][key].append(float(rec[key]))
        if rec["follow_upper_mean"] is not None:
            by_action[action]["follow_upper_mean"].append(float(rec["follow_upper_mean"]))
        if offset is not None:
            by_action[action]["upper_lower_offset"].append(float(offset))
        for method in METHODS:
            row = playback["methods"][method]
            if row["mpjpe_driver"] is not None:
                by_action[action][f"pb_{method}_driver"].append(float(row["mpjpe_driver"]))
            if row["mpjpe_pin"] is not None:
                by_action[action][f"pb_{method}_pin"].append(float(row["mpjpe_pin"]))
        stem = action.split(" ")[0]
        if stem in PLOT_ACTIONS and stem not in by_stem:
            by_stem[stem] = {
                **rec,
                "pose": x,
                "support": result["support"],
                "hand_roles": result["hand_roles"],
            }
        if (i + 1) % 10 == 0 or i + 1 == len(catalog):
            print(f"  {split} {i + 1}/{len(catalog)}", flush=True)

    n_events = [int(r["n_events"]) for r in reports]
    offsets = [float(r["upper_lower_offset"]) for r in reports if r["upper_lower_offset"] is not None]
    summary: dict[str, object] = {
        "split": split,
        "claim": "FK-dynamics keys: support / hand-object / free-driver breaks",
        "n_clips": len(reports),
        "detect": extract_kw,
        "mean_n_events": _mean([float(v) for v in n_events]),
        "median_n_events": float(np.median(n_events)) if n_events else 0.0,
        "mean_n_lower": _mean([float(r["n_lower"]) for r in reports]),
        "mean_n_upper": _mean([float(r["n_upper"]) for r in reports]),
        "mean_n_support": _mean([float(r["n_support"]) for r in reports]),
        "mean_n_knee": _mean([float(r["n_knee"]) for r in reports]),
        "mean_n_hand_object": _mean([float(r["n_hand_object"]) for r in reports]),
        "mean_n_inflect": _mean([float(r["n_inflect"]) for r in reports]),
        "mean_n_keys_with_anchors": _mean([float(r["n_keys"]) for r in reports]),
        "mean_frac_lower_support": _mean([float(r["frac_lower_support"]) for r in reports]),
        "mean_n_high_foot_contact": _mean([float(r["n_high_foot_contact"]) for r in reports]),
        "median_upper_lower_offset": float(np.median(offsets)) if offsets else None,
        "mean_follow_lower_mm": _mean([float(r["follow_lower_mean"]) for r in reports]),
        "mean_follow_upper_mm": _mean(
            [float(r["follow_upper_mean"]) for r in reports if r["follow_upper_mean"] is not None]
        ),
        "mean_follow_lower_frac": _mean([float(r["follow_lower_frac"]) for r in reports]),
        "mean_follow_upper_frac": _mean(
            [float(r["follow_upper_frac"]) for r in reports if r["follow_upper_frac"] is not None]
        ),
        "playback": {
            "claim": "same pin/ballistic rule for v9, even, and random; drivers only",
            "methods": {},
        },
        "by_action": {},
    }
    for method in METHODS:
        summary["playback"]["methods"][method] = {
            "mpjpe_driver": _mean(
                [
                    float(r["playback"][method]["mpjpe_driver"])
                    for r in reports
                    if r["playback"][method]["mpjpe_driver"] is not None
                ]
            ),
            "mpjpe_pin": _mean(
                [
                    float(r["playback"][method]["mpjpe_pin"])
                    for r in reports
                    if r["playback"][method]["mpjpe_pin"] is not None
                ]
            ),
            "mpjpe_free": _mean(
                [
                    float(r["playback"][method]["mpjpe_free"])
                    for r in reports
                    if r["playback"][method]["mpjpe_free"] is not None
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
            "mean_n_support": _mean(buckets["n_support"]),
            "mean_n_knee": _mean(buckets["n_knee"]),
            "mean_n_hand_object": _mean(buckets["n_hand_object"]),
            "mean_n_inflect": _mean(buckets["n_inflect"]),
            "mean_follow_lower_mm": _mean(buckets["follow_lower_mean"]),
            "mean_follow_upper_mm": _mean(buckets["follow_upper_mean"]) if buckets["follow_upper_mean"] else None,
            "playback_v9_driver": _mean(buckets["pb_v9_driver"]),
            "playback_even_driver": _mean(buckets["pb_even_driver"]),
            "playback_v9_pin": _mean(buckets["pb_v9_pin"]),
            "playback_even_pin": _mean(buckets["pb_even_pin"]),
        }
        if buckets["upper_lower_offset"]:
            row["median_upper_lower_offset"] = float(np.median(buckets["upper_lower_offset"]))
        summary["by_action"][action] = row
    examples = [by_stem[name] for name in PLOT_ACTIONS if name in by_stem][: int(num_plots)]
    return {"summary": summary, "reports": reports, "examples": examples}


def _print_playback(playback: dict[str, object]) -> None:
    print(playback.get("claim", ""))
    print(f"{'method':<10} {'keys':>7} {'driver':>10} {'pin':>10} {'free':>10}")
    methods = playback.get("methods") or {}
    for name in METHODS:
        row = methods[name]
        print(
            f"{name:<10} {row['n_keys']:7.1f} {row['mpjpe_driver']:10.1f} "
            f"{row['mpjpe_pin']:10.1f} {row['mpjpe_free']:10.1f}"
        )


def _shade_support(ax, t: np.ndarray, flag: np.ndarray, color: str, ymin: float, ymax: float) -> None:
    on = np.asarray(flag, dtype=bool)
    if on.size != t.size or not np.any(on):
        return
    ax.fill_between(t, ymin, ymax, where=on, color=color, alpha=0.12, linewidth=0)


def _plot_examples(out_dir: Path, examples: list[dict[str, object]]) -> None:
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    rf = ALL.index("r_foot")
    lf = ALL.index("l_foot")
    for i, ex in enumerate(examples):
        x = np.asarray(ex["pose"], dtype=np.float64)
        support = np.asarray(ex["support"], dtype=bool)
        t = np.arange(x.shape[0])
        lower = np.asarray(ex["keys_lower"], dtype=np.int64)
        upper = np.asarray(ex["keys_upper"], dtype=np.int64)
        fig, axes = plt.subplots(2, 1, figsize=(9.5, 5.6), sharex=True)
        zmin = float(min(x[:, R_FOOT, 2].min(), x[:, L_FOOT, 2].min()))
        zmax = float(max(x[:, R_FOOT, 2].max(), x[:, L_FOOT, 2].max()))
        _shade_support(axes[0], t, support[:, rf], "#dc2626", zmin, zmax)
        _shade_support(axes[0], t, support[:, lf], "#2563eb", zmin, zmax)
        axes[0].plot(t, x[:, R_FOOT, 2], color="#dc2626", lw=1.0, label="r foot Z")
        axes[0].plot(t, x[:, L_FOOT, 2], color="#2563eb", lw=1.0, label="l foot Z")
        if lower.size:
            axes[0].scatter(lower, x[lower, R_FOOT, 2], c="#111827", s=18, zorder=3, label="lower keys")
        axes[0].set_ylabel("mm")
        axes[0].set_title(f"{ex['action']}  S{ex['subject']}  events={ex['n_events']}")
        axes[0].legend(loc="upper right", fontsize=8)
        ls = np.linalg.norm(np.diff(x[:, L_HAND], axis=0, prepend=x[:1, L_HAND]), axis=-1)
        rs = np.linalg.norm(np.diff(x[:, R_HAND], axis=0, prepend=x[:1, R_HAND]), axis=-1)
        axes[1].plot(t, ls, color="#059669", lw=1.0, label="l hand speed")
        axes[1].plot(t, rs, color="#d97706", lw=1.0, label="r hand speed")
        if upper.size:
            yu = 0.5 * (ls[upper] + rs[upper])
            axes[1].scatter(upper, yu, c="#7c3aed", s=18, zorder=3, label="upper keys")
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
    if detect_pose_representation(data_root, splits[0]) != "xyz":
        print("Warning: expected xyz split")

    combined: dict[str, object] = {"splits": {}}
    for split in splits:
        out = run_dir if len(splits) == 1 else run_dir / split
        payload = evaluate_split(
            data_root=data_root,
            split=split,
            extract_kw=extract_kw,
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
