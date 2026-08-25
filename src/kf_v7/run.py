"""Run residual-entropy keyframe detection on a Human3.6M xyz split.

    PYTHONPATH=src python -m kf_v7.run --data-root runs/human36m_xyz --split val --pool events
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import numpy as np
from torch.utils.data import DataLoader

from data_utils import MotionWindowDataset, load_split_npz
from kf_v6.train import detect_pose_representation
from kf_v7.curves import mean_h_curve, plot_entropy_overlay
from kf_v7.detect import extract_keys


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="KFNetV7 residual-entropy keyframe detector.")
    p.add_argument("--data-root", type=str, default="runs/human36m_xyz")
    p.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    p.add_argument(
        "--splits",
        type=str,
        default=None,
        help="Comma-separated splits or 'all' (train,val,test). Overrides --split.",
    )
    p.add_argument("--run-dir", type=str, default="runs/kf_v7_event")
    p.add_argument("--seq-len", type=int, default=96)
    p.add_argument("--window-stride", type=int, default=None)
    p.add_argument("--max-keys", type=int, default=16)
    p.add_argument("--min-keys", type=int, default=0)
    p.add_argument("--rel-tol", type=float, default=0.02)
    p.add_argument("--abs-tol", type=float, default=1e-4)
    p.add_argument("--edge", type=int, default=2)
    p.add_argument("--place-weight", type=float, default=1.0)
    p.add_argument("--interp", type=str, default="gp", choices=["gp", "linear"])
    p.add_argument("--gp-lengthscale", type=float, default=12.0)
    p.add_argument("--gp-jitter", type=float, default=1.0e-6)
    p.add_argument("--pool", type=str, default="events", choices=["events", "all"])
    p.add_argument("--joint-weight", type=str, default="hop_inv", choices=["hop_inv", "legacy"])
    p.add_argument("--event-edge", type=int, default=4)
    p.add_argument("--event-max-peaks", type=int, default=12)
    p.add_argument("--event-min-gap", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-plots", type=int, default=8)
    p.add_argument("--compare-events", action="store_true", default=True)
    p.add_argument("--no-compare-events", dest="compare_events", action="store_false")
    p.add_argument("--event-delta", type=float, default=8.0)
    return p.parse_args()


def _greedy_f1(pred: np.ndarray, gt: np.ndarray, delta: float) -> tuple[float, float, float]:
    pred = np.unique(np.asarray(pred, dtype=np.int64))
    gt = np.unique(np.asarray(gt, dtype=np.int64))
    if pred.size == 0 and gt.size == 0:
        return 1.0, 1.0, 1.0
    if pred.size == 0 or gt.size == 0:
        return 0.0, 0.0, 0.0
    taken: set[int] = set()
    hits = 0
    for p in pred.tolist():
        best_j = -1
        best_d = float(delta) + 1.0
        for j, g in enumerate(gt.tolist()):
            if j in taken:
                continue
            d = abs(int(p) - int(g))
            if d <= delta and d < best_d:
                best_d = float(d)
                best_j = j
        if best_j >= 0:
            taken.add(best_j)
            hits += 1
    prec = hits / pred.size
    rec = hits / gt.size
    f1 = 0.0 if prec + rec <= 0 else 2.0 * prec * rec / (prec + rec)
    return float(f1), float(prec), float(rec)


def _plot_curves(
    out_dir: Path,
    mean_h: np.ndarray,
    examples: list[dict[str, object]],
) -> None:
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    ax.plot(np.arange(mean_h.size), mean_h, marker="o", ms=3)
    ax.set_xlabel("iteration (keys absorbed)")
    ax.set_ylabel("mean sequence entropy H")
    ax.set_title("Residual entropy vs greedy steps")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "entropy_vs_iter.png", dpi=120)
    plt.close(fig)

    for i, ex in enumerate(examples):
        fig, axes = plt.subplots(2, 1, figsize=(7.5, 4.8), sharex=False)
        score = np.asarray(ex["score_init"], dtype=np.float64)
        score = np.where(np.isfinite(score), score, np.nan)
        axes[0].plot(score, lw=1.0, color="#334155")
        keys = np.asarray(ex["keys"], dtype=np.int64)
        if keys.size:
            axes[0].scatter(keys, score[keys], c="#dc2626", s=22, zorder=3, label="keys")
        axes[0].set_ylabel(r"$h_t$ (init)")
        axes[0].set_title(f"window {ex['index']}  n={int(ex['n_keys'])}")
        axes[0].legend(loc="upper right", fontsize=8)
        h = np.asarray(ex["H"], dtype=np.float64)
        axes[1].plot(np.arange(h.size), h, marker="o", ms=3, color="#1d4ed8")
        axes[1].set_xlabel("iteration")
        axes[1].set_ylabel("H")
        fig.tight_layout()
        fig.savefig(out_dir / f"example_{i:02d}.png", dpi=120)
        plt.close(fig)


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


def extract_kwargs(args: argparse.Namespace) -> dict[str, object]:
    return {
        "max_keys": args.max_keys,
        "min_keys": args.min_keys,
        "rel_tol": args.rel_tol,
        "abs_tol": args.abs_tol,
        "edge": args.edge,
        "place_weight": args.place_weight,
        "interp": args.interp,
        "gp_lengthscale": args.gp_lengthscale,
        "gp_jitter": args.gp_jitter,
        "pool": args.pool,
        "joint_weight": args.joint_weight,
        "event_edge": args.event_edge,
        "event_max_peaks": args.event_max_peaks,
        "event_min_gap": args.event_min_gap,
    }


def evaluate_split(
    *,
    data_root: Path,
    split: str,
    seq_len: int,
    stride: int,
    batch_size: int,
    extract_kw: dict[str, object],
    compare_events: bool,
    event_delta: float,
    num_plots: int,
    pool: str,
) -> dict[str, object]:
    poses, labels = load_split_npz(data_root, split)
    dataset = MotionWindowDataset(
        poses, labels, seq_len=seq_len, stride=stride, normalize_windows=False
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    n_keys: list[int] = []
    n_iters: list[int] = []
    n_peaks: list[int] = []
    h0: list[float] = []
    h_end: list[float] = []
    mpjpe_end: list[float] = []
    f1s: list[float] = []
    precs: list[float] = []
    recs: list[float] = []
    h_by_iter: list[list[float]] = []
    examples: list[dict[str, object]] = []
    reports: list[dict[str, object]] = []
    window_index = 0

    print(f"Windows: {len(dataset)} split={split} seq_len={seq_len} stride={stride}")
    for batch, _ in loader:
        x_b = batch.numpy()
        for i in range(x_b.shape[0]):
            x = x_b[i]
            result = extract_keys(x, **extract_kw)
            keys = np.asarray(result["keys"], dtype=np.int64)
            h = np.asarray(result["H"], dtype=np.float64)
            n_keys.append(int(result["n_keys"]))
            n_iters.append(int(result["n_iters"]))
            n_peaks.append(int(result["n_event_peaks"]))
            h0.append(float(h[0]))
            h_end.append(float(h[-1]))
            mpjpe_end.append(float(np.asarray(result["mpjpe"])[-1]))
            h_by_iter.append(h.tolist())
            rec = {
                "index": window_index,
                "keys": keys.tolist(),
                "n_keys": int(result["n_keys"]),
                "n_iters": int(result["n_iters"]),
                "n_event_peaks": int(result["n_event_peaks"]),
                "event_peaks": np.asarray(result["event_peaks"]).tolist(),
                "H": h.tolist(),
                "mpjpe": np.asarray(result["mpjpe"]).tolist(),
            }
            if compare_events:
                gt = np.asarray(result["event_peaks"], dtype=np.int64)
                f1, prec, rec_v = _greedy_f1(keys, gt, event_delta)
                f1s.append(f1)
                precs.append(prec)
                recs.append(rec_v)
                rec["event_f1"] = f1
                rec["event_prec"] = prec
                rec["event_rec"] = rec_v
            reports.append(rec)
            if len(examples) < int(num_plots):
                examples.append(
                    {
                        "index": window_index,
                        "keys": keys,
                        "n_keys": int(result["n_keys"]),
                        "H": h,
                        "score_init": result["score_init"],
                    }
                )
            window_index += 1
        if window_index % 200 < batch_size:
            print(f"  {split} processed {window_index}/{len(dataset)}", flush=True)

    mean_h = mean_h_curve(h_by_iter)
    summary = {
        "split": split,
        "interp": extract_kw.get("interp"),
        "pool": extract_kw.get("pool"),
        "joint_weight": extract_kw.get("joint_weight"),
        "gp_lengthscale": float(extract_kw.get("gp_lengthscale", 0.0)),
        "gp_jitter": float(extract_kw.get("gp_jitter", 0.0)),
        "n_windows": len(n_keys),
        "mean_n_keys": float(np.mean(n_keys)) if n_keys else 0.0,
        "median_n_keys": float(np.median(n_keys)) if n_keys else 0.0,
        "mean_n_event_peaks": float(np.mean(n_peaks)) if n_peaks else 0.0,
        "mean_n_iters": float(np.mean(n_iters)) if n_iters else 0.0,
        "mean_H0": float(np.mean(h0)) if h0 else 0.0,
        "mean_H_end": float(np.mean(h_end)) if h_end else 0.0,
        "mean_H_drop": float(np.mean(np.asarray(h0) - np.asarray(h_end))) if h0 else 0.0,
        "mean_mpjpe_end": float(np.mean(mpjpe_end)) if mpjpe_end else 0.0,
        "key_count_hist": {
            str(k): int(np.sum(np.asarray(n_keys) == k))
            for k in range(int(extract_kw.get("max_keys", 16)) + 1)
        },
        "mean_H_curve": mean_h.tolist(),
    }
    if f1s:
        summary["event_f1_mean"] = float(np.mean(f1s))
        summary["event_prec_mean"] = float(np.mean(precs))
        summary["event_rec_mean"] = float(np.mean(recs))
        summary["event_overlap_note"] = (
            "With pool=events, keys are a subset of the frozen event peaks; recall is the "
            "fraction of those peaks kept after the entropy stop rule. Not a trained detector."
            if str(pool) == "events"
            else "Overlap with kinematic event peaks is a diagnostic, not the training target."
        )
    return {
        "summary": summary,
        "mean_h": mean_h,
        "examples": examples,
        "reports": reports,
        "h_by_iter": h_by_iter,
    }


def _write_split_outputs(
    out_dir: Path,
    payload: dict[str, object],
    *,
    num_plots: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    summary = payload["summary"]
    mean_h = np.asarray(payload["mean_h"], dtype=np.float64)
    examples = payload["examples"]
    reports = payload["reports"]
    _plot_curves(plots_dir, mean_h, examples[: int(num_plots)])
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (out_dir / "reports.jsonl").open("w", encoding="utf-8") as f:
        for row in reports:
            f.write(json.dumps(row) + "\n")


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root).expanduser().resolve()
    run_dir = Path(args.run_dir).expanduser().resolve()
    splits = _split_list(args)
    stride = int(args.window_stride) if args.window_stride is not None else int(args.seq_len)
    extract_kw = extract_kwargs(args)
    rep = detect_pose_representation(data_root, splits[0])
    if rep != "xyz":
        print(f"Warning: expected xyz split, got pose_representation={rep}")

    curves: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}
    all_h: list[list[float]] = []
    combined: dict[str, object] = {"splits": {}}

    for split in splits:
        out = run_dir if len(splits) == 1 else run_dir / split
        payload = evaluate_split(
            data_root=data_root,
            split=split,
            seq_len=args.seq_len,
            stride=stride,
            batch_size=args.batch_size,
            extract_kw=extract_kw,
            compare_events=bool(args.compare_events),
            event_delta=float(args.event_delta),
            num_plots=args.num_plots,
            pool=args.pool,
        )
        _write_split_outputs(out, payload, num_plots=args.num_plots)
        summary = payload["summary"]
        combined["splits"][split] = {k: summary[k] for k in summary if k != "mean_H_curve"}
        curves[split] = np.asarray(payload["mean_h"], dtype=np.float64)
        counts[split] = int(summary["n_windows"])
        all_h.extend(payload["h_by_iter"])
        print(json.dumps({k: summary[k] for k in summary if k != "mean_H_curve"}, indent=2))
        print(f"Wrote {out / 'metrics.json'}")

    if len(splits) > 1:
        pooled = mean_h_curve(all_h)
        plots = run_dir / "plots"
        plot_entropy_overlay(
            plots / "entropy_vs_iter.png",
            curves,
            counts=counts,
            pooled=pooled,
            pooled_n=len(all_h),
            title="Residual entropy vs greedy steps  (train / val / test)",
        )
        combined["n_windows"] = len(all_h)
        combined["mean_H_curve_all"] = pooled.tolist()
        combined["mean_n_keys"] = float(
            np.average(
                [combined["splits"][s]["mean_n_keys"] for s in splits],
                weights=[counts[s] for s in splits],
            )
        )
        (run_dir / "metrics.json").write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote overlay {plots / 'entropy_vs_iter.png'}")


if __name__ == "__main__":
    main()
