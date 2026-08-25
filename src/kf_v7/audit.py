"""Four-layer audit of v7 keyframes. Does not change ``extract_keys``.

    PYTHONPATH=src python -m kf_v7.audit \\
      --data-root runs/human36m_xyz --split val --out-dir runs/kf_v7_gp/audit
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
from dataview.human36m_view import H36M_CHAIN_EDGES
from kf_v6.train import detect_pose_representation
from kf_v7.curves import mean_h_curve, plot_entropy_curve
from kf_v7.detect import extract_keys
from kf_v7.proxies import (
    border_fraction,
    ee_acc_mag,
    even_grid,
    eligible_mask,
    foot_height,
    foot_speed,
    gap_cv,
    grid_alignment,
    match_sets,
    proxy_peaks,
    reconstruct_mpjpe,
    topk_foot_speed_min,
    topk_from_score,
)

FOCUS_ACTIONS = (
    "Walking",
    "WalkingDog",
    "WalkTogether",
    "Sitting",
    "SittingDown",
    "Waiting",
    "Directions",
)
PROXY_NAMES = ("foot_speed_min", "foot_height_min", "ee_acc_max")
METHODS = ("v7", "grid", "h_init", "footmin")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Audit v7 keys against kinematics and same-K baselines.")
    p.add_argument("--data-root", type=str, default="runs/human36m_xyz")
    p.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    p.add_argument("--out-dir", type=str, default="runs/kf_v7_event/audit")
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
    p.add_argument("--hit-delta", type=float, default=4.0)
    p.add_argument("--border", type=int, default=4)
    p.add_argument("--proxy-edge", type=int, default=4)
    p.add_argument("--foot-gap", type=int, default=6)
    p.add_argument("--acc-gap", type=int, default=8)
    p.add_argument("--vis-per-action", type=int, default=2)
    return p.parse_args()


def _load_actions(data_root: Path, split: str) -> list[str]:
    payload = np.load(data_root / f"{split}.npz", allow_pickle=True)
    if "actions" in payload.files:
        raw = payload["actions"]
        return [str(a) for a in np.asarray(raw).reshape(-1).tolist()]
    labels = np.asarray(payload["labels"]).reshape(-1)
    return [f"class_{int(i)}" for i in labels.tolist()]


def _nanmean(xs: list[float]) -> float:
    arr = np.asarray(xs, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else float("nan")


def _match_table(rows: list[dict[str, float]]) -> dict[str, float]:
    """Mean precision over windows with predictions; mean recall over windows with peaks."""
    if not rows:
        return {"f1": float("nan"), "prec": float("nan"), "rec": float("nan"), "mean_n_gt": float("nan")}
    prec_rows = [r for r in rows if r["n_pred"] > 0]
    rec_rows = [r for r in rows if r["n_gt"] > 0]
    f1_rows = [r for r in rows if r["n_pred"] > 0 and r["n_gt"] > 0]
    return {
        "f1": _nanmean([r["f1"] for r in f1_rows]),
        "prec": _nanmean([r["prec"] for r in prec_rows]),
        "rec": _nanmean([r["rec"] for r in rec_rows]),
        "mean_n_gt": _nanmean([r["n_gt"] for r in rows]),
        "n_windows_prec": float(len(prec_rows)),
        "n_windows_rec": float(len(rec_rows)),
    }


def _baselines(
    x: np.ndarray,
    k: int,
    *,
    edge: int,
    score_init: np.ndarray,
    foot_gap: int,
) -> dict[str, np.ndarray]:
    t = int(x.shape[0])
    elig = eligible_mask(t, edge)
    return {
        "grid": even_grid(k, t, edge),
        "h_init": topk_from_score(score_init, k, eligible=elig),
        "footmin": topk_foot_speed_min(x, k, edge=edge, min_gap=foot_gap),
    }


def _draw_skeleton(ax, pose: np.ndarray) -> None:
    p = np.asarray(pose, dtype=np.float64)
    xs, zs = p[:, 0], p[:, 2]
    for chain in H36M_CHAIN_EDGES.values():
        for i, j in chain:
            ax.plot([xs[i], xs[j]], [zs[i], zs[j]], color="#334155", lw=1.0)
    ax.scatter(xs, zs, s=8, c="#0f172a", zorder=3)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def _plot_nkeys(path: Path, by_action: dict[str, list[int]]) -> None:
    import matplotlib.pyplot as plt

    names = sorted(by_action.keys())
    means = [float(np.mean(by_action[n])) if by_action[n] else 0.0 for n in names]
    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    ax.bar(np.arange(len(names)), means, color="#1d4ed8")
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(names, rotation=40, ha="right")
    ax.set_ylabel("mean n_keys")
    ax.set_title("Layer 1: key count by action")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_time_hist(path: Path, all_keys: np.ndarray, seq_len: int) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    ax.hist(all_keys, bins=min(seq_len, 32), range=(0, seq_len), color="#334155", rwidth=0.9)
    ax.set_xlabel("key time (frames)")
    ax.set_ylabel("count")
    ax.set_title("Layer 1: pooled key times")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_layer3(
    path: Path,
    mpjpe: dict[str, float],
    proxy_prec: dict[str, dict[str, float]],
    *,
    delta: float,
) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    xs = np.arange(len(METHODS))
    axes[0].bar(xs, [mpjpe[m] for m in METHODS], color="#0f766e")
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(METHODS)
    axes[0].set_ylabel("mean leftover MPJPE (mm)")
    axes[0].set_title("Layer 3: codec residual (same K, same GP)")
    axes[0].grid(True, axis="y", alpha=0.3)

    width = 0.25
    colors = {"foot_speed_min": "#dc2626", "foot_height_min": "#d97706", "ee_acc_max": "#7c3aed"}
    for i, name in enumerate(PROXY_NAMES):
        axes[1].bar(
            xs + (i - 1) * width,
            [proxy_prec[m][name] for m in METHODS],
            width=width,
            label=name,
            color=colors[name],
        )
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(METHODS)
    axes[1].set_ylabel("mean precision")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_title(f"Layer 3: proxy precision (δ={delta:g} frames)")
    axes[1].legend(fontsize=7, loc="upper right")
    axes[1].grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_window(
    path: Path,
    x: np.ndarray,
    keys: np.ndarray,
    proxies: dict[str, np.ndarray],
    *,
    action: str,
    index: int,
    n_keys: int,
) -> None:
    import matplotlib.pyplot as plt

    t = int(x.shape[0])
    times = np.arange(t)
    h = foot_height(x)
    spd = foot_speed(x)
    acc = ee_acc_mag(x)
    fig = plt.figure(figsize=(10.5, 7.2))
    gs = fig.add_gridspec(4, 4, height_ratios=[1.1, 1.1, 1.0, 1.2], hspace=0.45, wspace=0.15)
    ax_h = fig.add_subplot(gs[0, :])
    ax_s = fig.add_subplot(gs[1, :])
    ax_a = fig.add_subplot(gs[2, :])
    ax_h.plot(times, h[:, 0], lw=1.0, color="#b91c1c", label="right foot Z")
    ax_h.plot(times, h[:, 1], lw=1.0, color="#1d4ed8", label="left foot Z")
    ax_s.plot(times, spd[:, 0], lw=1.0, color="#b91c1c", label="right foot speed")
    ax_s.plot(times, spd[:, 1], lw=1.0, color="#1d4ed8", label="left foot speed")
    ax_a.plot(times, acc, lw=1.0, color="#334155", label="EE acc")
    for ax in (ax_h, ax_s, ax_a):
        for k in keys.tolist():
            ax.axvline(int(k), color="#dc2626", lw=1.1, alpha=0.85)
        ax.grid(True, alpha=0.25)
    for p in proxies["foot_height_min"].tolist():
        ax_h.axvline(int(p), color="#16a34a", lw=0.8, ls="--", alpha=0.7)
    for p in proxies["foot_speed_min"].tolist():
        ax_s.axvline(int(p), color="#ca8a04", lw=0.8, ls="--", alpha=0.7)
    for p in proxies["ee_acc_max"].tolist():
        ax_a.axvline(int(p), color="#7c3aed", lw=0.8, ls="--", alpha=0.7)
    ax_h.set_ylabel("height (mm)")
    ax_s.set_ylabel("speed (mm/fr)")
    ax_a.set_ylabel("acc (mm/fr²)")
    ax_h.set_title(f"{action}  window {index}  n_keys={n_keys}  red=v7  dashed=proxy")
    ax_h.legend(loc="upper right", fontsize=7, ncol=2)
    ax_s.legend(loc="upper right", fontsize=7, ncol=2)
    ax_a.legend(loc="upper right", fontsize=7)
    show = keys.tolist()[:4]
    if not show:
        show = [max(t // 5, 0), max(2 * t // 5, 0), max(3 * t // 5, 0), max(min(t - 1, 4 * t // 5), 0)]
    while len(show) < 4:
        show.append(int(show[-1]))
    for c, frame in enumerate(show):
        ax = fig.add_subplot(gs[3, c])
        _draw_skeleton(ax, x[int(frame)])
        ax.set_title(f"t={int(frame)}", fontsize=8)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    plots = out_dir / "plots"
    vis = plots / "windows"
    plots.mkdir(parents=True, exist_ok=True)
    vis.mkdir(parents=True, exist_ok=True)

    rep = detect_pose_representation(data_root, args.split)
    if rep != "xyz":
        print(f"Warning: expected xyz split, got pose_representation={rep}")

    poses, labels = load_split_npz(data_root, args.split)
    actions = _load_actions(data_root, args.split)
    stride = int(args.window_stride) if args.window_stride is not None else int(args.seq_len)
    dataset = MotionWindowDataset(
        poses, labels, seq_len=args.seq_len, stride=stride, normalize_windows=False
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    interp_kw = dict(
        interp=args.interp,
        gp_lengthscale=args.gp_lengthscale,
        gp_jitter=args.gp_jitter,
        joint_weight=args.joint_weight,
    )
    detect_kw = dict(
        **interp_kw,
        pool=args.pool,
        event_edge=args.event_edge,
        event_max_peaks=args.event_max_peaks,
        event_min_gap=args.event_min_gap,
    )
    n_keys: list[int] = []
    border: list[float] = []
    grid_ratio: list[float] = []
    gaps: list[float] = []
    all_key_times: list[int] = []
    by_action_n: dict[str, list[int]] = defaultdict(list)
    proxy_v7: dict[str, list[dict[str, float]]] = {n: [] for n in PROXY_NAMES}
    proxy_by_action: dict[str, dict[str, list[dict[str, float]]]] = defaultdict(
        lambda: {n: [] for n in PROXY_NAMES}
    )
    method_mpjpe: dict[str, list[float]] = {m: [] for m in METHODS}
    method_proxy: dict[str, dict[str, list[dict[str, float]]]] = {
        m: {n: [] for n in PROXY_NAMES} for m in METHODS
    }
    vis_budget: dict[str, int] = {a: 0 for a in FOCUS_ACTIONS}
    vis_rows: list[dict[str, object]] = []
    h_by_iter: list[list[float]] = []

    window_index = 0
    print(f"Audit windows: {len(dataset)} split={args.split} interp={args.interp} pool={args.pool}")
    for batch, _ in loader:
        x_b = batch.numpy()
        for i in range(x_b.shape[0]):
            x = np.asarray(x_b[i], dtype=np.float64)
            si, _start = dataset.windows[window_index]
            action = actions[int(si)] if int(si) < len(actions) else "unknown"
            result = extract_keys(
                x,
                max_keys=args.max_keys,
                min_keys=args.min_keys,
                rel_tol=args.rel_tol,
                abs_tol=args.abs_tol,
                edge=args.edge,
                place_weight=args.place_weight,
                **detect_kw,
            )
            keys = np.asarray(result["keys"], dtype=np.int64)
            k = int(keys.size)
            t = int(x.shape[0])
            n_keys.append(k)
            by_action_n[action].append(k)
            all_key_times.extend(keys.tolist())
            h_by_iter.append(np.asarray(result["H"], dtype=np.float64).tolist())
            border.append(border_fraction(keys, t, args.border))
            align = grid_alignment(keys, t, args.edge)
            grid_ratio.append(float(align["ratio"]))
            gaps.append(gap_cv(keys, t))

            peaks = proxy_peaks(
                x, edge=args.proxy_edge, foot_gap=args.foot_gap, acc_gap=args.acc_gap
            )
            for name in PROXY_NAMES:
                stats = match_sets(keys, peaks[name], args.hit_delta)
                proxy_v7[name].append(stats)
                proxy_by_action[action][name].append(stats)

            score_init = np.asarray(result["score_init"], dtype=np.float64)
            bl = _baselines(
                x, k, edge=args.edge, score_init=score_init, foot_gap=args.foot_gap
            )
            bl["v7"] = keys
            for method in METHODS:
                mk = np.asarray(bl[method], dtype=np.int64)
                method_mpjpe[method].append(
                    reconstruct_mpjpe(x, mk, **interp_kw)
                )
                for name in PROXY_NAMES:
                    method_proxy[method][name].append(match_sets(mk, peaks[name], args.hit_delta))

            if action in vis_budget and vis_budget[action] < int(args.vis_per_action):
                vis_budget[action] += 1
                vis_rows.append(
                    {
                        "action": action,
                        "index": window_index,
                        "x": x,
                        "keys": keys,
                        "peaks": peaks,
                        "n_keys": k,
                    }
                )
            window_index += 1
        if window_index % 200 < args.batch_size:
            print(f"processed {window_index}/{len(dataset)}", flush=True)

    layer1 = {
        "n_windows": len(n_keys),
        "mean_n_keys": _nanmean([float(v) for v in n_keys]),
        "median_n_keys": float(np.median(n_keys)) if n_keys else 0.0,
        "mean_border_fraction": _nanmean(border),
        "mean_grid_mae_ratio": _nanmean(grid_ratio),
        "mean_gap_cv": _nanmean(gaps),
        "n_keys_by_action": {
            a: {
                "n_windows": len(vs),
                "mean": float(np.mean(vs)),
                "median": float(np.median(vs)),
            }
            for a, vs in sorted(by_action_n.items())
        },
        "note": (
            "grid_mae_ratio ≪ 0.15 and gap_cv ≪ 0.3 would mean keys sit on an even grid. "
            "border_fraction uses the first/last --border frames."
        ),
    }
    layer2 = {
        "delta_frames": float(args.hit_delta),
        "overall": {n: _match_table(proxy_v7[n]) for n in PROXY_NAMES},
        "by_action": {
            a: {n: _match_table(proxy_by_action[a][n]) for n in PROXY_NAMES}
            for a in sorted(proxy_by_action.keys())
        },
        "note": (
            "Three proxies are scored separately. Precision = fraction of v7 keys near a proxy peak. "
            "Not the v6 event-map F1."
        ),
    }
    layer3_mpjpe = {m: _nanmean(method_mpjpe[m]) for m in METHODS}
    layer3_prec = {
        m: {n: _match_table(method_proxy[m][n])["prec"] for n in PROXY_NAMES} for m in METHODS
    }
    layer3 = {
        "same_k": True,
        "interpolant": args.interp,
        "mean_mpjpe_mm": layer3_mpjpe,
        "mean_proxy_precision": layer3_prec,
        "mean_proxy_f1": {
            m: {n: _match_table(method_proxy[m][n])["f1"] for n in PROXY_NAMES} for m in METHODS
        },
        "note": (
            "MPJPE is leftover after the same interpolant; lower means a better knot set, not better detection. "
            "footmin is a contact-like baseline with the same K."
        ),
    }

    _plot_nkeys(plots / "n_keys_by_action.png", {a: by_action_n[a] for a in by_action_n})
    _plot_time_hist(plots / "key_time_hist.png", np.asarray(all_key_times, dtype=np.int64), args.seq_len)
    fig_l3 = plots / "layer3_samek.png"
    _plot_layer3(fig_l3, layer3_mpjpe, layer3_prec, delta=float(args.hit_delta))
    mean_h = mean_h_curve(h_by_iter)
    plot_entropy_curve(
        plots / "entropy_vs_iter.png",
        mean_h,
        title=f"Residual entropy vs greedy steps  ({args.split})",
        label=str(args.split),
    )
    vis_manifest = []
    for row in vis_rows:
        fname = f"{row['action']}_{int(row['index']):03d}.png"
        _plot_window(
            vis / fname,
            np.asarray(row["x"]),
            np.asarray(row["keys"]),
            row["peaks"],
            action=str(row["action"]),
            index=int(row["index"]),
            n_keys=int(row["n_keys"]),
        )
        vis_manifest.append({"file": fname, "action": row["action"], "index": int(row["index"]), "n_keys": int(row["n_keys"])})

    summary = {
        "split": args.split,
        "interp": args.interp,
        "pool": args.pool,
        "joint_weight": args.joint_weight,
        "gp_lengthscale": float(args.gp_lengthscale),
        "seq_len": int(args.seq_len),
        "hit_delta": float(args.hit_delta),
        "mean_H0": float(mean_h[0]) if mean_h.size else 0.0,
        "mean_H_end": float(mean_h[-1]) if mean_h.size else 0.0,
        "mean_H_curve": mean_h.tolist(),
        "layer1_sanity": layer1,
        "layer2_proxies": layer2,
        "layer3_baselines": layer3,
        "layer4_visuals": vis_manifest,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(
        {
            "layer1": {k: layer1[k] for k in layer1 if k != "n_keys_by_action"},
            "n_keys_by_action": layer1["n_keys_by_action"],
            "layer2_overall": layer2["overall"],
            "layer3_mpjpe": layer3_mpjpe,
            "layer3_prec": layer3_prec,
            "n_visuals": len(vis_manifest),
            "out": str(out_dir),
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
