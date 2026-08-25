"""Score iter9 (v10) keys on the v8 1 s suffix-forecast protocol.

Same windows, same frozen predictor, same K-matched baselines as
``kf_v8.run``. Detection for v10 runs only on the prefix (causal, like v8).
Protocol anchors 0..anchor_end are always kept.

    PYTHONPATH=src python -m kf_v8.run_v10_keys --split val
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
from kf_v8.detect import extract_keys as extract_v8
from kf_v8.forecast import (
    all_times,
    even_times,
    forecast_suffix,
    random_times,
    suffix_errors,
)
from kf_v8.run import _load_actions, _mean, _parse_horizons, _split_list, extract_kwargs
from kf_v10.detect import extract_keys as extract_v10
from kf_v10.encode import load_encoder

METHODS = (
    "v8",
    "v10",
    "last",
    "even_v8",
    "even_v10",
    "random_v8",
    "random_v10",
    "all_prefix",
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="v8 1 s forecast with v8 surprise keys and v10 iter9 keys."
    )
    p.add_argument("--data-root", type=str, default="runs/human36m_xyz")
    p.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    p.add_argument("--splits", type=str, default=None)
    p.add_argument("--run-dir", type=str, default="runs/kf_v8_1s_iter9keys")
    p.add_argument("--encoder", type=str, default="runs/kf_v10/iter6/encoder_best.pt")
    p.add_argument("--seq-len", type=int, default=76)
    p.add_argument("--window-stride", type=int, default=None)
    p.add_argument("--prefix-len", type=int, default=64)
    p.add_argument("--horizons", type=str, default="12")
    p.add_argument("--anchor-end", type=int, default=2)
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
    p.add_argument("--v10-eps", type=float, default=80.0)
    p.add_argument("--v10-min-gap", type=int, default=6)
    p.add_argument("--v10-v-pin", type=float, default=20.0)
    p.add_argument("--v10-v-release", type=float, default=34.0)
    p.add_argument("--v10-omega-min", type=float, default=0.018)
    p.add_argument("--v10-max-drivers", type=int, default=4)
    p.add_argument("--v10-driver-scale", type=float, default=0.4)
    p.add_argument("--v10-d-min", type=float, default=8.0)
    p.add_argument("--v10-d-max", type=float, default=40.0)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-plots", type=int, default=8)
    p.add_argument("--max-windows", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="")
    return p.parse_args()


def _pick_device(requested: str) -> str:
    text = str(requested or "").strip()
    if text:
        return text
    import torch

    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def v10_extract_kwargs(args: argparse.Namespace) -> dict[str, object]:
    return {
        "anchor_end": int(args.anchor_end),
        "eps": float(args.v10_eps),
        "min_gap": int(args.v10_min_gap),
        "v_pin": float(args.v10_v_pin),
        "v_release": float(args.v10_v_release),
        "omega_min": float(args.v10_omega_min),
        "max_drivers": int(args.v10_max_drivers),
        "d_min": float(args.v10_d_min),
        "d_max": float(args.v10_d_max),
        "driver_scale": float(args.v10_driver_scale),
        "include_end_anchor": False,
    }


def _protocol_keys(detected: np.ndarray, *, length: int, anchor_end: int) -> np.ndarray:
    t = int(length)
    last = min(max(int(anchor_end), -1), t - 1)
    anchors = np.arange(last + 1, dtype=np.int64) if last >= 0 and t > 0 else np.zeros((0,), dtype=np.int64)
    raw = np.asarray(detected, dtype=np.int64).reshape(-1)
    raw = raw[(raw >= 0) & (raw < t)]
    if anchors.size == 0 and raw.size == 0:
        return np.zeros((0,), dtype=np.int64)
    return np.unique(np.concatenate([anchors, raw]))


def _evaluate_window(
    x: np.ndarray,
    *,
    prefix_len: int,
    horizons: tuple[int, ...],
    extract_kw: dict[str, object],
    v10_kw: dict[str, object],
    vel_lengthscale: float,
    joint_weight: str,
    rng: np.random.Generator,
    forecast_kw: dict[str, object],
    encoder: object | None,
    device: str,
) -> dict[str, object]:
    x = np.asarray(x, dtype=np.float64)
    t = int(x.shape[0])
    t_pre = min(max(int(prefix_len), 2), t - 1) if t > 2 else max(t - 1, 1)
    suffix = x[t_pre:]
    n_future = int(suffix.shape[0])
    prefix = x[:t_pre]
    v8_det = extract_v8(prefix, **extract_kw)
    v10_det = extract_v10(prefix, encoder=encoder, device=device, **v10_kw)
    keys_v8 = np.asarray(v8_det["keys"], dtype=np.int64)
    keys_v10 = _protocol_keys(
        np.asarray(v10_det["keys"], dtype=np.int64),
        length=t_pre,
        anchor_end=int(v10_kw.get("anchor_end", 2)),
    )
    k_v8 = max(int(keys_v8.size), 1)
    k_v10 = max(int(keys_v10.size), 1)
    knots = {
        "v8": keys_v8,
        "v10": keys_v10,
        "last": np.asarray([t_pre - 1], dtype=np.int64),
        "even_v8": even_times(k_v8, t_pre),
        "even_v10": even_times(k_v10, t_pre),
        "random_v8": random_times(k_v8, t_pre, rng),
        "random_v10": random_times(k_v10, t_pre, rng),
        "all_prefix": all_times(t_pre),
    }
    row: dict[str, object] = {
        "prefix_len": t_pre,
        "suffix_len": n_future,
        "keys": keys_v10.tolist(),
        "keys_v8": keys_v8.tolist(),
        "keys_v10": keys_v10.tolist(),
        "n_keys": int(keys_v10.size),
        "n_keys_v8": int(keys_v8.size),
        "n_keys_v10": int(keys_v10.size),
        "n_anchors": int(v8_det.get("n_anchors", 0)),
        "n_extra": int(keys_v10.size - min(int(v10_kw.get("anchor_end", 2)) + 1, t_pre)),
        "n_extra_v8": int(v8_det.get("n_extra", 0)),
        "n_events_v10": int(v10_det.get("n_events", 0)),
        "n_residual_v10": int(v10_det.get("n_residual", 0)),
        "n_role_v10": int(v10_det.get("n_role", 0)),
        "anchors": np.asarray(v8_det.get("anchors", []), dtype=np.int64).tolist(),
        "quiet": bool(v8_det.get("quiet", False)),
        "tail_energy": float(v8_det.get("tail_energy", 0.0)),
        "k_baseline_v8": k_v8,
        "k_baseline_v10": k_v10,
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
            **forecast_kw,
        )
        preds[name] = pred
        err = suffix_errors(pred, suffix, joint_weight=joint_weight, horizons=horizons)
        for key, value in err.items():
            row[f"{name}_{key}"] = value
    row["score"] = np.asarray(v8_det["score"], dtype=np.float64)
    row["preds"] = preds
    row["suffix"] = suffix
    return row


def _hist(counts: list[int], cap: int) -> dict[str, int]:
    arr = np.asarray(counts, dtype=np.int64)
    hi = max(int(cap), int(arr.max()) if arr.size else 0)
    return {str(k): int(np.sum(arr == k)) for k in range(hi + 1)}


def _summarize(
    rows: list[dict[str, object]],
    *,
    split: str,
    extract_kw: dict[str, object],
    v10_kw: dict[str, object],
    horizons: tuple[int, ...],
    prefix_len: int,
    vel_lengthscale: float,
    by_action: dict[str, dict[str, list[float]]],
    encoder_path: str,
) -> dict[str, object]:
    n_v8 = [int(r["n_keys_v8"]) for r in rows]
    n_v10 = [int(r["n_keys_v10"]) for r in rows]
    summary: dict[str, object] = {
        "split": split,
        "claim": (
            "v8 1s suffix forecast; v10 keys from iter9 detector on the prefix. "
            "Not FK playback, not semantic event detection."
        ),
        "n_windows": len(rows),
        "prefix_len": int(prefix_len),
        "horizons": list(horizons),
        "vel_lengthscale": float(vel_lengthscale),
        "detect_v8": extract_kw,
        "detect_v10": {k: v for k, v in v10_kw.items() if k not in {"encoder"}},
        "encoder": encoder_path,
        "mean_n_keys_v8": _mean([float(k) for k in n_v8]),
        "mean_n_keys_v10": _mean([float(k) for k in n_v10]),
        "median_n_keys_v8": float(np.median(n_v8)) if n_v8 else 0.0,
        "median_n_keys_v10": float(np.median(n_v10)) if n_v10 else 0.0,
        "mean_n_extra_v8": _mean([float(r.get("n_extra_v8", 0)) for r in rows]),
        "mean_n_events_v10": _mean([float(r.get("n_events_v10", 0)) for r in rows]),
        "mean_n_residual_v10": _mean([float(r.get("n_residual_v10", 0)) for r in rows]),
        "mean_n_role_v10": _mean([float(r.get("n_role_v10", 0)) for r in rows]),
        "key_count_hist_v8": _hist(n_v8, int(extract_kw.get("max_keys", 16))),
        "key_count_hist_v10": _hist(n_v10, 32),
        "methods": {},
    }
    metrics = ("mpjpe_mm", "mpjpe_weighted") + tuple(f"mpjpe_mm_h{h}" for h in horizons) + tuple(
        f"mpjpe_weighted_h{h}" for h in horizons
    )
    for method in METHODS:
        block: dict[str, object] = {}
        for metric in metrics:
            values = [float(r[f"{method}_{metric}"]) for r in rows]
            block[metric] = _mean(values)
            block[f"{metric}_median"] = float(np.median(values)) if values else 0.0
        summary["methods"][method] = block
    v8_mm = float(summary["methods"]["v8"]["mpjpe_mm"])
    v10_mm = float(summary["methods"]["v10"]["mpjpe_mm"])
    even_v8 = float(summary["methods"]["even_v8"]["mpjpe_mm"])
    even_v10 = float(summary["methods"]["even_v10"]["mpjpe_mm"])
    last = float(summary["methods"]["last"]["mpjpe_mm"])
    all_pre = float(summary["methods"]["all_prefix"]["mpjpe_mm"])
    summary["deltas_mm"] = {
        "v10_minus_v8": v10_mm - v8_mm,
        "v8_minus_even_v8": v8_mm - even_v8,
        "v10_minus_even_v10": v10_mm - even_v10,
        "v10_minus_last": v10_mm - last,
        "v10_minus_all_prefix": v10_mm - all_pre,
        "v8_minus_all_prefix": v8_mm - all_pre,
    }
    summary["quiet_frac"] = _mean([1.0 if r.get("quiet") else 0.0 for r in rows])
    if by_action:
        action_out: dict[str, object] = {}
        for action, buckets in sorted(by_action.items()):
            action_out[action] = {
                "n_windows": len(buckets["n_keys_v8"]),
                "mean_n_keys_v8": _mean(buckets["n_keys_v8"]),
                "mean_n_keys_v10": _mean(buckets["n_keys_v10"]),
            }
            for method in METHODS:
                for h in horizons:
                    key = f"{method}_mpjpe_mm_h{h}"
                    action_out[action][key] = _mean(buckets[key])
        summary["by_action"] = action_out
    return summary


def _plot_bars(path: Path, summary: dict[str, object], horizons: tuple[int, ...]) -> None:
    import matplotlib.pyplot as plt

    methods = ("v8", "v10", "last", "even_v8", "even_v10", "all_prefix")
    fig, axes = plt.subplots(1, len(horizons), figsize=(5.2 * len(horizons), 3.8), sharey=True)
    if len(horizons) == 1:
        axes = [axes]
    colors = {
        "v8": "#dc2626",
        "v10": "#ea580c",
        "last": "#64748b",
        "even_v8": "#2563eb",
        "even_v10": "#7c3aed",
        "all_prefix": "#059669",
    }
    for ax, h in zip(axes, horizons):
        vals = [float(summary["methods"][m][f"mpjpe_mm_h{h}"]) for m in methods]
        ax.bar(methods, vals, color=[colors[m] for m in methods])
        ax.set_title(f"horizon {h} frames")
        ax.set_ylabel("suffix MPJPE (mm)")
        ax.tick_params(axis="x", rotation=30)
        ax.grid(True, axis="y", alpha=0.3)
    fig.suptitle("v8 1s protocol  ·  same predictor  ·  lower is more useful keys")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_key_hist(path: Path, hist_v8: dict[str, int], hist_v10: dict[str, int]) -> None:
    import matplotlib.pyplot as plt

    ks = sorted({int(k) for k in hist_v8} | {int(k) for k in hist_v10})
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    width = 0.4
    x = np.asarray(ks, dtype=np.float64)
    ax.bar(x - width / 2, [int(hist_v8.get(str(k), 0)) for k in ks], width, color="#dc2626", label="v8")
    ax.bar(x + width / 2, [int(hist_v10.get(str(k), 0)) for k in ks], width, color="#ea580c", label="v10")
    ax.set_xlabel("n keys on prefix")
    ax.set_ylabel("windows")
    ax.legend()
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
        keys_v8 = np.asarray(ex["keys_v8"], dtype=np.int64)
        keys_v10 = np.asarray(ex["keys_v10"], dtype=np.int64)
        suffix = np.asarray(ex["suffix"], dtype=np.float64)
        preds: dict[str, np.ndarray] = ex["preds"]
        t_pre = int(ex["prefix_len"])
        fig, axes = plt.subplots(2, 1, figsize=(8.0, 5.4), sharex=False)
        axes[0].plot(score, lw=1.0, color="#334155")
        if keys_v8.size:
            axes[0].scatter(
                keys_v8,
                score[np.clip(keys_v8, 0, max(score.size - 1, 0))],
                c="#dc2626",
                s=22,
                zorder=3,
                label="v8 keys",
            )
        if keys_v10.size:
            y = score[np.clip(keys_v10, 0, max(score.size - 1, 0))]
            axes[0].scatter(keys_v10, y, c="#ea580c", s=28, zorder=2, marker="s", label="v10 keys")
        axes[0].legend(loc="upper right", fontsize=8)
        axes[0].axvline(t_pre - 0.5, color="#94a3b8", ls="--", lw=0.8)
        axes[0].set_ylabel(r"v8 relative surprise $\tilde s_t$")
        axes[0].set_title(
            f"window {ex['index']}  v8 n={int(ex['n_keys_v8'])}  "
            f"v10 n={int(ex['n_keys_v10'])}  prefix={t_pre}"
        )
        truth_x = suffix[:, 0, 0]
        tax = np.arange(t_pre, t_pre + truth_x.size)
        axes[1].plot(tax, truth_x, color="#0f172a", lw=1.4, label="suffix GT (root X)")
        style = {
            "v8": ("#dc2626", 1.6),
            "v10": ("#ea580c", 1.6),
            "last": ("#64748b", 1.0),
            "even_v8": ("#2563eb", 1.0),
            "even_v10": ("#7c3aed", 1.0),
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
    v10_kw: dict[str, object],
    vel_lengthscale: float,
    num_plots: int,
    max_windows: int,
    seed: int,
    forecast_kw: dict[str, object],
    encoder: object | None,
    device: str,
    encoder_path: str,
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
        f"stride={stride} prefix={prefix_len} horizons={horizons} device={device}"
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
                v10_kw=v10_kw,
                vel_lengthscale=vel_lengthscale,
                joint_weight=joint_weight,
                rng=rng,
                forecast_kw=forecast_kw,
                encoder=encoder,
                device=device,
            )
            si = int(dataset.windows[window_index][0])
            action = actions[si] if si < len(actions) else f"class_{int(y_b[i])}"
            row["index"] = window_index
            row["action"] = action
            rec = {k: row[k] for k in row if k not in {"score", "preds", "suffix"}}
            reports.append(rec)
            rows.append(row)
            by_action[action]["n_keys_v8"].append(float(row["n_keys_v8"]))
            by_action[action]["n_keys_v10"].append(float(row["n_keys_v10"]))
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
        v10_kw=v10_kw,
        horizons=horizons,
        prefix_len=prefix_len,
        vel_lengthscale=vel_lengthscale,
        by_action=by_action,
        encoder_path=encoder_path,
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
    _plot_key_hist(
        plots / "n_keys.png",
        summary["key_count_hist_v8"],
        summary["key_count_hist_v10"],
    )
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
    v10_kw = v10_extract_kwargs(args)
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
    device = _pick_device(args.device)
    encoder_path = str(Path(args.encoder).expanduser())
    encoder = load_encoder(encoder_path, device=device) if encoder_path else None
    print(f"encoder={encoder_path} device={device}")

    combined: dict[str, object] = {
        "splits": {},
        "claim": "v8 1s suffix forecast with v8 keys and v10 iter9 keys",
    }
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
            v10_kw=v10_kw,
            vel_lengthscale=float(args.vel_lengthscale),
            num_plots=int(args.num_plots),
            max_windows=int(args.max_windows),
            seed=int(args.seed),
            forecast_kw=forecast_kw,
            encoder=encoder,
            device=device,
            encoder_path=encoder_path,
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
            "mean_n_keys_v8": summary["mean_n_keys_v8"],
            "mean_n_keys_v10": summary["mean_n_keys_v10"],
            "methods": {
                name: {"mpjpe_mm": block["mpjpe_mm"]}
                for name, block in summary["methods"].items()
            },
            "deltas_mm": summary["deltas_mm"],
        }
        print(json.dumps(slim, indent=2))
        print(f"Wrote {out / 'metrics.json'}")

    if len(splits) > 1:
        (run_dir / "metrics.json").write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
