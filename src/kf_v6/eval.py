"""Evaluate a KFNetV6 checkpoint on a split, optionally dumping keyframe reports and frames.

    PYTHONPATH=src python -m kf_v6.eval --checkpoint runs/kf_v6/checkpoints/best.pt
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
import torch
from torch.utils.data import DataLoader

from data_utils import (
    MotionWindowDataset,
    extract_temporal_window,
    load_split_npz,
    normalize_window,
)
from dataview import Human36mDataView
from kf_v6.device import resolve_device
from kf_v6.extract import extract_keyframes, extract_slot_keyframes
from kf_v6.losses import training_loss
from kf_v6.train import (
    default_train_args,
    detect_pose_representation,
    build_model,
)
from kinematics.h36m_fk import angles_sequence_to_xyz, angles_sequence_to_xyz_torch, pa_mpjpe, spatial_mpjpe


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate KFNetV6 checkpoint.")
    p.add_argument("--data-root", type=str, default="runs/human36m_parsed")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--window-stride", type=int, default=None)
    p.add_argument("--raw-angle-window-norm", action="store_true")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--output", type=str, default=None)
    p.add_argument("--num-visualizations", type=int, default=5)
    p.add_argument("--vis-dir", type=str, default="runs/kf_v6_visualizations")
    p.add_argument("--per-frame-comparison", action="store_true", default=True)
    p.add_argument(
        "--no-per-frame-comparison",
        dest="per_frame_comparison",
        action="store_false",
    )
    p.add_argument("--key-threshold", type=float, default=0.35)
    p.add_argument("--key-suppress-scale", type=float, default=0.5)
    p.add_argument("--w-rec", type=float, default=None)
    p.add_argument("--w-dyn", type=float, default=None)
    p.add_argument("--w-rate", type=float, default=None)
    p.add_argument("--w-place", type=float, default=None)
    p.add_argument("--w-dur", type=float, default=None)
    p.add_argument("--w-mkin", type=float, default=None)
    p.add_argument("--w-sparse", type=float, default=None)
    p.add_argument("--w-slot", type=float, default=None)
    p.add_argument("--w-bias", type=float, default=None)
    return p.parse_args()


def merge_train_config(ckpt_cfg: dict) -> argparse.Namespace:
    base = default_train_args()
    for k, v in ckpt_cfg.items():
        if hasattr(base, k):
            setattr(base, k, v)
    return base


def override_weights(args: argparse.Namespace, ckpt_cfg: dict) -> dict[str, float]:
    w = {
        "w_rec": float(ckpt_cfg.get("w_rec", 1.0)),
        "w_dyn": float(ckpt_cfg.get("w_dyn", 0.25)),
        "w_rate": float(ckpt_cfg.get("w_rate", 2.0)),
        "w_place": float(ckpt_cfg.get("w_place", 0.15)),
        "w_dur": float(ckpt_cfg.get("w_dur", 0.0)),
        "w_mkin": float(ckpt_cfg.get("w_mkin", 0.2)),
        "w_sparse": float(ckpt_cfg.get("w_sparse", 0.8)),
        "w_slot": float(ckpt_cfg.get("w_slot", 0.1)),
        "w_bias": float(ckpt_cfg.get("w_bias", 0.0)),
    }
    mapping = {
        "w_rec": args.w_rec,
        "w_dyn": args.w_dyn,
        "w_rate": args.w_rate,
        "w_place": args.w_place,
        "w_dur": args.w_dur,
        "w_mkin": args.w_mkin,
        "w_sparse": args.w_sparse,
        "w_slot": args.w_slot,
        "w_bias": getattr(args, "w_bias", None),
    }
    for key, val in mapping.items():
        if val is not None:
            w[key] = float(val)
    return w


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    ckpt_path = Path(args.checkpoint).expanduser().resolve()
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = dict(ckpt.get("config", {}))
    train_ns = merge_train_config(cfg)

    seq_len = int(args.seq_len) if args.seq_len is not None else int(cfg.get("seq_len", 96))
    train_ns.seq_len = seq_len

    data_root = Path(args.data_root).expanduser().resolve()
    rep = detect_pose_representation(data_root, args.split)
    poses, labels = load_split_npz(data_root, args.split)
    stride = args.window_stride
    if stride is None:
        stride = cfg.get("val_window_stride", None)
        stride = int(seq_len if stride is None else stride)
    stride = max(1, int(stride))
    raw_norm_flag = bool(args.raw_angle_window_norm or cfg.get("raw_angle_window_norm", False))
    normalize_windows = not (rep in ("raw_angles", "xyz") and not raw_norm_flag)
    dataset = MotionWindowDataset(
        poses, labels, seq_len=seq_len, stride=stride, normalize_windows=normalize_windows
    )
    print(
        f"MotionWindowDataset: {len(dataset)} windows, stride={stride}, "
        f"seq_len={seq_len}, norm={normalize_windows}, rep={rep}"
    )
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )

    num_joints = int(ckpt.get("num_joints", poses[0].shape[1]))
    circular_angles = bool(ckpt.get("circular_angles", rep == "raw_angles"))
    model = build_model(num_joints, train_ns, circular_angles).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    weights = override_weights(args, cfg)
    vis_dir = Path(args.vis_dir).expanduser().resolve()
    vis_dir.mkdir(parents=True, exist_ok=True)
    viewer = Human36mDataView()

    totals: dict[str, float] = {}
    n = 0
    saved = 0
    frame_figures_saved = 0
    sample_offset = 0
    keyframe_reports: list[dict[str, object]] = []
    metric_keys = (
        "mpjpe",
        "rec_loss",
        "dyn_loss",
        "density_rate_loss",
        "density_place_loss",
        "duration_loss",
        "motion_kinematic_loss",
        "sparse_loss",
        "slot_loss",
        "slot_energy",
        "event_hit",
        "event_prec",
        "event_f1",
        "event_dist",
        "border_key_rate",
        "match_hit",
        "match_fp",
        "match_fn",
        "n_event_peaks",
        "n_used_slots",
        "soft_key_count",
        "n_hard_keys",
        "avg_copy_gate",
        "avg_duration",
        "avg_periodicity",
        "avg_intensity",
        "avg_target_rate",
        "first_frame_score",
        "last_frame_score",
        "placement_entropy",
    )
    spatial_keys = ("spatial_mpjpe", "pa_mpjpe")

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            _, aux, recon = model(x, return_aux=True, return_reconstruction=True)
            loss = training_loss(aux, weights)
            bs = int(x.size(0))
            n += bs
            totals["loss"] = totals.get("loss", 0.0) + float(loss.item()) * bs
            for k in metric_keys:
                totals[k] = totals.get(k, 0.0) + float(aux[k].detach().item()) * bs
            if rep == "xyz":
                totals["spatial_mpjpe"] = totals.get("spatial_mpjpe", 0.0) + float(
                    spatial_mpjpe(recon["x_recon"], recon["x_input"]).item()
                ) * bs
                totals["pa_mpjpe"] = totals.get("pa_mpjpe", 0.0) + float(
                    pa_mpjpe(recon["x_recon"], recon["x_input"]).item()
                ) * bs
            elif rep == "raw_angles":
                xyz_hat = angles_sequence_to_xyz_torch(recon["x_recon"])
                xyz_gt = angles_sequence_to_xyz_torch(recon["x_input"])
                totals["spatial_mpjpe"] = totals.get("spatial_mpjpe", 0.0) + float(
                    spatial_mpjpe(xyz_hat, xyz_gt).item()
                ) * bs
                totals["pa_mpjpe"] = totals.get("pa_mpjpe", 0.0) + float(
                    pa_mpjpe(xyz_hat, xyz_gt).item()
                ) * bs

            if saved < args.num_visualizations:
                labels_b = y.detach().cpu().numpy().tolist()
                for i in range(bs):
                    if saved >= args.num_visualizations:
                        break
                    window_flat_idx = sample_offset + i
                    si, st = dataset.windows[window_flat_idx]
                    raw_pose = np.asarray(poses[si], dtype=np.float32)
                    chunk, _ = extract_temporal_window(
                        raw_pose, seq_len, start=st, crop_mode="first"
                    )
                    win_np = normalize_window(chunk) if normalize_windows else chunk
                    win_tensor = torch.from_numpy(win_np).float().unsqueeze(0).to(device)
                    _, _, raw_recon = model(
                        win_tensor, return_aux=True, return_reconstruction=True
                    )
                    x_in = raw_recon["x_input"][0].detach().cpu().numpy()
                    x_out = raw_recon["x_recon"][0].detach().cpu().numpy()
                    if "slot_attn" in raw_recon:
                        slot_np = raw_recon["slot_attn"][0].detach().cpu().numpy()
                        usage_np = None
                        if "slot_usage" in raw_recon:
                            usage_np = raw_recon["slot_usage"][0].detach().cpu().numpy()
                        keys = extract_slot_keyframes(slot_np, usage_np)
                        score = raw_recon["copy_gate"][0].detach().cpu().numpy()
                    elif "copy_gate" in raw_recon:
                        score = raw_recon["copy_gate"][0].detach().cpu().numpy()
                        duration_tmp = np.asarray(
                            raw_recon["duration"][0].detach().cpu().numpy(), dtype=np.float64
                        )
                        if duration_tmp.ndim > 1:
                            duration_tmp = duration_tmp.mean(axis=-1)
                        keys = extract_keyframes(
                            score,
                            duration_tmp,
                            threshold=float(args.key_threshold),
                            suppress_scale=float(args.key_suppress_scale),
                        )
                    else:
                        score = raw_recon["inflection_score"][0].detach().cpu().numpy()
                        duration_tmp = np.asarray(
                            raw_recon["duration"][0].detach().cpu().numpy(), dtype=np.float64
                        )
                        if duration_tmp.ndim > 1:
                            duration_tmp = duration_tmp.mean(axis=-1)
                        keys = extract_keyframes(
                            score,
                            duration_tmp,
                            threshold=float(args.key_threshold),
                            suppress_scale=float(args.key_suppress_scale),
                        )
                    duration = np.asarray(
                        raw_recon["duration"][0].detach().cpu().numpy(), dtype=np.float64
                    )
                    if duration.ndim > 1:
                        duration = duration.mean(axis=-1)
                    key_durations = duration[keys].tolist() if keys.size else []
                    report = {
                        "sample_visualization_index": saved,
                        "window_index": int(window_flat_idx),
                        "sequence_index": int(si),
                        "window_start": int(st),
                        "label": int(labels_b[i]),
                        "keyframe_positions": keys.tolist(),
                        "keyframe_durations": key_durations,
                        "soft_key_count": float(keys.size)
                        if "slot_attn" in raw_recon
                        else float(score.sum()),
                        "target_rate": float(raw_recon["target_rate"][0].detach().cpu()),
                        "periodicity": float(raw_recon["periodicity"][0].detach().cpu()),
                        "first_frame_score": float(score[0]),
                        "last_frame_score": float(score[-1]),
                    }
                    keyframe_reports.append(report)
                    print(
                        f"[keyframes] sample={saved} seq={si} start={st} "
                        f"positions={keys.tolist()} n={int(keys.size)} "
                        f"soft={float(report['soft_key_count']):.2f} period={report['periodicity']:.3f}"
                    )
                    if args.per_frame_comparison:
                        sample_dir = vis_dir / f"{args.split}_sample_{saved:03d}"
                        sample_dir.mkdir(parents=True, exist_ok=True)
                        if rep == "raw_angles":
                            in_xyz = angles_sequence_to_xyz(x_in)
                            out_xyz = angles_sequence_to_xyz(x_out)
                        else:
                            in_xyz, out_xyz = x_in, x_out
                        for t in range(x_in.shape[0]):
                            out_path = sample_dir / f"{t:04d}.png"
                            viewer.view_comparative_frame(
                                frame_a=in_xyz[t],
                                frame_b=out_xyz[t],
                                output_path=out_path,
                                title=(
                                    f"{args.split} sample={saved} seq={si} t={t} "
                                    f"label={labels_b[i]}"
                                ),
                                color_a="red",
                                color_b="blue",
                            )
                            frame_figures_saved += 1
                    saved += 1
            sample_offset += bs
            _ = recon

    averaged = {k: totals.get(k, 0.0) / max(1, n) for k in ("loss", *metric_keys)}
    if rep in ("raw_angles", "xyz"):
        for k in spatial_keys:
            averaged[k] = totals.get(k, 0.0) / max(1, n)
    metrics = {
        "split": args.split,
        "num_windows": n,
        "window_stride": stride,
        "seq_len": seq_len,
        "pose_representation": rep,
        "window_normalized": bool(normalize_windows),
        "circular_angles": circular_angles,
        **averaged,
        "num_visualizations_saved": saved,
        "num_frame_figures_saved": frame_figures_saved,
        "per_frame_comparison": args.per_frame_comparison,
        "visualization_dir": str(vis_dir),
        "keyframe_reports": keyframe_reports,
        "checkpoint": str(ckpt_path),
    }
    summary = {k: v for k, v in metrics.items() if k != "keyframe_reports"}
    print(json.dumps(summary, indent=2))
    print(json.dumps({"keyframe_reports": keyframe_reports}, indent=2))

    if args.output:
        output_path = Path(args.output).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote metrics to {output_path}")


if __name__ == "__main__":
    main()
