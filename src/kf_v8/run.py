"""Run causal-surprise keyframe detection and suffix-forecast evaluation.

    PYTHONPATH=src python -m kf_v8.run --data-root runs/human36m_xyz --split val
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
from torch.utils.data import DataLoader

from data_utils import MotionWindowDataset, load_split_npz
from kf_v6.train import detect_pose_representation
from kf_v8.detect import extract_keys
from kf_v8.forecast import (
    all_times,
    even_times,
    forecast_suffix,
    random_times,
    suffix_errors,
)

METHODS = ("v8", "last", "even", "random", "all_prefix")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="KFNetV8 causal-surprise detector + suffix forecast.")
    p.add_argument("--data-root", type=str, default="runs/human36m_xyz")
    p.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    p.add_argument(
        "--splits",
        type=str,
        default=None,
        help="Comma-separated splits or 'all'. Overrides --split.",
    )
    p.add_argument("--run-dir", type=str, default="runs/kf_v8_1s")
    p.add_argument("--seq-len", type=int, default=76)
    p.add_argument("--window-stride", type=int, default=None)
    p.add_argument("--prefix-len", type=int, default=64)
    p.add_argument(
        "--horizons",
        type=str,
        default="12",
        help="Suffix lengths to score, in frames. 12 frames is about 1 s at 12.5 fps.",
    )
    p.add_argument(
        "--anchor-end",
        type=int,
        default=2,
        help="Always keep frames 0..N as keys (0=pose, 1=+velocity, 2=+acceleration).",
    )
    p.add_argument("--max-keys", type=int, default=16)
    p.add_argument("--min-keys", type=int, default=0)
    p.add_argument("--edge-left", type=int, default=2)
    p.add_argument("--edge-right", type=int, default=0)
    p.add_argument("--min-gap", type=int, default=6)
    p.add_argument("--rel-thresh", type=float, default=0.25)
    p.add_argument("--energy-smooth", type=int, default=5)
    p.add_argument("--energy-floor", type=float, default=16.0)
    p.add_argument("--raw-floor", type=float, default=1.0)
    p.add_argument("--min-energy", type=float, default=10.0)
    p.add_argument("--energy-tail", type=int, default=8)
    p.add_argument("--fade-energy", type=float, default=120.0)
    p.add_argument("--fade-tau", type=float, default=8.0)
    p.add_argument("--recency", type=float, default=24.0)
    p.add_argument("--joint-weight", type=str, default="hop_inv", choices=["hop_inv", "legacy"])
    p.add_argument("--vel-lengthscale", type=float, default=16.0)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-plots", type=int, default=8)
    p.add_argument("--max-windows", type=int, default=0, help="0 = all windows.")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def _split_list(args: argparse.Namespace) -> list[str]:
    raw = getattr(args, "splits", None)
    if raw:
        text = str(raw).strip().lower()
        if text == "all":
            return ["train", "val", "test"]
        names = [s.strip() for s in text.split(",") if s.strip()]
        allowed = {"train", "val", "test"}
        bad = [s for s in names if s not in allowed]
        if bad:
            raise ValueError(f"unknown splits {bad}; expected train, val, test")
        return names
    return [str(args.split)]


def _parse_horizons(text: str) -> tuple[int, ...]:
    parts = [int(s.strip()) for s in str(text).split(",") if s.strip()]
    if not parts:
        raise ValueError("horizons must be a comma-separated list of positive ints")
    return tuple(parts)


def extract_kwargs(args: argparse.Namespace) -> dict[str, object]:
    return {
        "max_keys": int(args.max_keys),
        "min_keys": int(args.min_keys),
        "edge_left": int(args.edge_left),
        "edge_right": int(args.edge_right),
        "min_gap": int(args.min_gap),
        "rel_thresh": float(args.rel_thresh),
        "energy_smooth": int(args.energy_smooth),
        "energy_floor": float(args.energy_floor),
        "raw_floor": float(args.raw_floor),
        "min_energy": float(args.min_energy),
        "energy_tail": int(args.energy_tail),
        "recency": float(args.recency),
        "anchor_end": int(args.anchor_end),
        "joint_weight": str(args.joint_weight),
    }


def _load_actions(data_root: Path, split: str) -> list[str]:
    payload = np.load(data_root / f"{split}.npz", allow_pickle=True)
    if "actions" in payload.files:
        return [str(a) for a in payload["actions"].tolist()]
    labels = np.asarray(payload["labels"]).reshape(-1)
    return [f"class_{int(i)}" for i in labels.tolist()]


def _mean(xs: list[float]) -> float:
    return float(np.mean(xs)) if xs else 0.0


def _evaluate_window(
    x: np.ndarray,
    *,
    prefix_len: int,
    horizons: tuple[int, ...],
    extract_kw: dict[str, object],
    vel_lengthscale: float,
    joint_weight: str,
    rng: np.random.Generator,
    forecast_kw: dict[str, object] | None = None,
) -> dict[str, object]:
    x = np.asarray(x, dtype=np.float64)
    t = int(x.shape[0])
    t_pre = min(max(int(prefix_len), 2), t - 1) if t > 2 else max(t - 1, 1)
    suffix = x[t_pre:]
    n_future = int(suffix.shape[0])
    prefix = x[:t_pre]
    detected = extract_keys(prefix, **extract_kw)
    keys = np.asarray(detected["keys"], dtype=np.int64)
    k = max(int(keys.size), 1)
    knots = {
        "v8": keys,
        "last": np.asarray([t_pre - 1], dtype=np.int64),
        "even": even_times(k, t_pre),
        "random": random_times(k, t_pre, rng),
        "all_prefix": all_times(t_pre),
    }
    row: dict[str, object] = {
        "prefix_len": t_pre,
        "suffix_len": n_future,
        "keys": keys.tolist(),
        "n_keys": int(keys.size),
        "n_anchors": int(detected.get("n_anchors", 0)),
        "n_extra": int(detected.get("n_extra", 0)),
        "anchors": np.asarray(detected.get("anchors", []), dtype=np.int64).tolist(),
        "quiet": bool(detected.get("quiet", False)),
        "tail_energy": float(detected.get("tail_energy", 0.0)),
        "k_baseline": k,
        "knots": {name: np.asarray(times).tolist() for name, times in knots.items()},
    }
    preds: dict[str, np.ndarray] = {}
    for name, times in knots.items():
        pred = forecast_suffix(
            prefix,
            times,
            n_future,
            lengthscale=vel_lengthscale,
            include_last=True,
            joint_weight=joint_weight,
            **(forecast_kw or {}),
        )
        preds[name] = pred
        err = suffix_errors(pred, suffix, joint_weight=joint_weight, horizons=horizons)
        for key, value in err.items():
            row[f"{name}_{key}"] = value
    row["score"] = np.asarray(detected["score"], dtype=np.float64)
    row["preds"] = preds
    row["suffix"] = suffix
    return row


def _summarize(
    rows: list[dict[str, object]],
    *,
    split: str,
    extract_kw: dict[str, object],
    horizons: tuple[int, ...],
    prefix_len: int,
    vel_lengthscale: float,
    by_action: dict[str, dict[str, list[float]]],
) -> dict[str, object]:
    n_keys = [int(r["n_keys"]) for r in rows]
    summary: dict[str, object] = {
        "split": split,
        "claim": "suffix forecast utility, not semantic event detection",
        "n_windows": len(rows),
        "prefix_len": int(prefix_len),
        "horizons": list(horizons),
        "vel_lengthscale": float(vel_lengthscale),
        "detect": extract_kw,
        "mean_n_keys": _mean([float(k) for k in n_keys]),
        "median_n_keys": float(np.median(n_keys)) if n_keys else 0.0,
        "mean_n_extra": _mean([float(r.get("n_extra", 0)) for r in rows]),
        "key_count_hist": {
            str(k): int(np.sum(np.asarray(n_keys) == k))
            for k in range(int(extract_kw.get("max_keys", 16)) + 1)
        },
        "methods": {},
    }
    metrics = ("mpjpe_mm", "mpjpe_weighted") + tuple(
        f"mpjpe_mm_h{h}" for h in horizons
    ) + tuple(f"mpjpe_weighted_h{h}" for h in horizons)
    for method in METHODS:
        block: dict[str, object] = {}
        for metric in metrics:
            values = [float(r[f"{method}_{metric}"]) for r in rows]
            block[metric] = _mean(values)
            block[f"{metric}_median"] = float(np.median(values)) if values else 0.0
        summary["methods"][method] = block
    summary["quiet_frac"] = _mean([1.0 if r.get("quiet") else 0.0 for r in rows])
    if by_action:
        action_out: dict[str, object] = {}
        for action, buckets in sorted(by_action.items()):
            action_out[action] = {
                "n_windows": len(buckets["n_keys"]),
                "mean_n_keys": _mean(buckets["n_keys"]),
            }
            for method in METHODS:
                for h in horizons:
                    key = f"{method}_mpjpe_mm_h{h}"
                    action_out[action][key] = _mean(buckets[key])
        summary["by_action"] = action_out
    return summary


def _plot_bars(path: Path, summary: dict[str, object], horizons: tuple[int, ...]) -> None:
    import matplotlib.pyplot as plt

    methods = list(METHODS)
    fig, axes = plt.subplots(1, len(horizons), figsize=(4.2 * len(horizons), 3.6), sharey=True)
    if len(horizons) == 1:
        axes = [axes]
    colors = {
        "v8": "#dc2626",
        "last": "#64748b",
        "even": "#2563eb",
        "random": "#7c3aed",
        "all_prefix": "#059669",
    }
    for ax, h in zip(axes, horizons):
        vals = [float(summary["methods"][m][f"mpjpe_mm_h{h}"]) for m in methods]
        ax.bar(methods, vals, color=[colors[m] for m in methods])
        ax.set_title(f"horizon {h} frames")
        ax.set_ylabel("suffix MPJPE (mm)")
        ax.tick_params(axis="x", rotation=30)
        ax.grid(True, axis="y", alpha=0.3)
    fig.suptitle("Same predictor, same K  ·  lower is more useful keys")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_key_hist(path: Path, hist: dict[str, int]) -> None:
    import matplotlib.pyplot as plt

    ks = sorted(int(k) for k in hist)
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    ax.bar(ks, [int(hist[str(k)]) for k in ks], color="#334155")
    ax.set_xlabel("n keys on prefix")
    ax.set_ylabel("windows")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_examples(
    out_dir: Path,
    examples: list[dict[str, object]],
    *,
    prefix_len: int,
) -> None:
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    for i, ex in enumerate(examples):
        score = np.asarray(ex["score"], dtype=np.float64)
        keys = np.asarray(ex["keys"], dtype=np.int64)
        suffix = np.asarray(ex["suffix"], dtype=np.float64)
        preds: dict[str, np.ndarray] = ex["preds"]
        t_pre = int(ex["prefix_len"])
        fig, axes = plt.subplots(2, 1, figsize=(8.0, 5.2), sharex=False)
        axes[0].plot(score, lw=1.0, color="#334155")
        anchors = np.asarray(ex.get("anchors", []), dtype=np.int64)
        extras = np.setdiff1d(keys, anchors)
        if anchors.size:
            axes[0].scatter(
                anchors,
                score[anchors],
                c="#2563eb",
                s=28,
                zorder=3,
                marker="s",
                label="start (pose / vel / acc)",
            )
        if extras.size:
            axes[0].scatter(extras, score[extras], c="#dc2626", s=22, zorder=3, label="surprise keys")
        if anchors.size or extras.size:
            axes[0].legend(loc="upper right", fontsize=8)
        axes[0].axvline(t_pre - 0.5, color="#94a3b8", ls="--", lw=0.8)
        axes[0].set_ylabel(r"relative surprise $\tilde s_t$")
        axes[0].set_title(
            f"window {ex['index']}  n={int(ex['n_keys'])}  prefix={t_pre}"
        )
        # Root translation along X as a readable 1-D forecast trace.
        truth_x = suffix[:, 0, 0]
        tax = np.arange(t_pre, t_pre + truth_x.size)
        axes[1].plot(tax, truth_x, color="#0f172a", lw=1.4, label="suffix GT (root X)")
        style = {
            "v8": ("#dc2626", 1.6),
            "last": ("#64748b", 1.0),
            "even": ("#2563eb", 1.0),
            "all_prefix": ("#059669", 1.0),
        }
        for name, (color, lw) in style.items():
            pred = np.asarray(preds[name], dtype=np.float64)
            axes[1].plot(tax, pred[:, 0, 0], color=color, lw=lw, label=name)
        axes[1].set_xlabel("frame")
        axes[1].set_ylabel("mm")
        axes[1].legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / f"example_{i:02d}.png", dpi=120)
        plt.close(fig)
        _ = prefix_len


def evaluate_split(
    *,
    data_root: Path,
    split: str,
    seq_len: int,
    stride: int,
    prefix_len: int,
    horizons: tuple[int, ...],
    batch_size: int,
    extract_kw: dict[str, object],
    vel_lengthscale: float,
    num_plots: int,
    max_windows: int,
    seed: int,
    forecast_kw: dict[str, object] | None = None,
) -> dict[str, object]:
    poses, labels = load_split_npz(data_root, split)
    actions = _load_actions(data_root, split)
    dataset = MotionWindowDataset(
        poses, labels, seq_len=seq_len, stride=stride, normalize_windows=False
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    joint_weight = str(extract_kw["joint_weight"])
    rows: list[dict[str, object]] = []
    examples: list[dict[str, object]] = []
    reports: list[dict[str, object]] = []
    by_action: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    window_index = 0
    limit = int(max_windows) if int(max_windows) > 0 else len(dataset)
    print(
        f"Windows: {len(dataset)} split={split} seq_len={seq_len} "
        f"stride={stride} prefix={prefix_len} horizons={horizons}"
    )
    for batch, y in loader:
        x_b = batch.numpy()
        y_b = y.numpy()
        for i in range(x_b.shape[0]):
            if window_index >= limit:
                break
            rng = np.random.default_rng(int(seed) + window_index)
            row = _evaluate_window(
                x_b[i],
                prefix_len=prefix_len,
                horizons=horizons,
                extract_kw=extract_kw,
                vel_lengthscale=vel_lengthscale,
                joint_weight=joint_weight,
                rng=rng,
                forecast_kw=forecast_kw,
            )
            si = int(dataset.windows[window_index][0])
            action = actions[si] if si < len(actions) else f"class_{int(y_b[i])}"
            row["index"] = window_index
            row["action"] = action
            rec = {
                k: row[k]
                for k in row
                if k not in {"score", "preds", "suffix"}
            }
            reports.append(rec)
            rows.append(row)
            by_action[action]["n_keys"].append(float(row["n_keys"]))
            for method in METHODS:
                for h in horizons:
                    key = f"{method}_mpjpe_mm_h{h}"
                    by_action[action][key].append(float(row[key]))
            if len(examples) < int(num_plots):
                examples.append(row)
            window_index += 1
        if window_index >= limit:
            break
        if window_index % 200 < batch_size:
            print(f"  {split} processed {window_index}/{min(limit, len(dataset))}", flush=True)
    summary = _summarize(
        rows,
        split=split,
        extract_kw=extract_kw,
        horizons=horizons,
        prefix_len=prefix_len,
        vel_lengthscale=vel_lengthscale,
        by_action=by_action,
    )
    if forecast_kw:
        summary["forecast"] = dict(forecast_kw)
    return {"summary": summary, "examples": examples, "reports": reports}


def _write_split_outputs(
    out_dir: Path,
    payload: dict[str, object],
    *,
    horizons: tuple[int, ...],
    prefix_len: int,
    num_plots: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    plots = out_dir / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    summary = payload["summary"]
    _plot_bars(plots / "suffix_mpjpe.png", summary, horizons)
    _plot_key_hist(plots / "n_keys.png", summary["key_count_hist"])
    _plot_examples(
        plots,
        payload["examples"][: int(num_plots)],
        prefix_len=prefix_len,
    )
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (out_dir / "reports.jsonl").open("w", encoding="utf-8") as f:
        for row in payload["reports"]:
            f.write(json.dumps(row) + "\n")


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root).expanduser().resolve()
    run_dir = Path(args.run_dir).expanduser().resolve()
    splits = _split_list(args)
    stride = int(args.window_stride) if args.window_stride is not None else int(args.seq_len)
    horizons = _parse_horizons(args.horizons)
    extract_kw = extract_kwargs(args)
    forecast_kw = {
        "min_energy": float(args.min_energy),
        "energy_tail": int(args.energy_tail),
        "energy_smooth": int(args.energy_smooth),
        "fade_energy": float(args.fade_energy),
        "fade_tau": float(args.fade_tau),
    }
    rep = detect_pose_representation(data_root, splits[0])
    if rep != "xyz":
        print(f"Warning: expected xyz split, got pose_representation={rep}")

    combined: dict[str, object] = {"splits": {}, "claim": "suffix forecast utility"}
    for split in splits:
        out = run_dir if len(splits) == 1 else run_dir / split
        payload = evaluate_split(
            data_root=data_root,
            split=split,
            seq_len=int(args.seq_len),
            stride=stride,
            prefix_len=int(args.prefix_len),
            horizons=horizons,
            batch_size=int(args.batch_size),
            extract_kw=extract_kw,
            vel_lengthscale=float(args.vel_lengthscale),
            num_plots=int(args.num_plots),
            max_windows=int(args.max_windows),
            seed=int(args.seed),
            forecast_kw=forecast_kw,
        )
        _write_split_outputs(
            out,
            payload,
            horizons=horizons,
            prefix_len=int(args.prefix_len),
            num_plots=int(args.num_plots),
        )
        summary = payload["summary"]
        combined["splits"][split] = summary
        slim = {
            "split": split,
            "n_windows": summary["n_windows"],
            "mean_n_keys": summary["mean_n_keys"],
            "methods": summary["methods"],
        }
        print(json.dumps(slim, indent=2))
        print(f"Wrote {out / 'metrics.json'}")

    if len(splits) > 1:
        (run_dir / "metrics.json").write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
