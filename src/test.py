from __future__ import annotations

import argparse
import json
from pathlib import Path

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
from model import STGT, STGT2, STGT3, STGT4, STGT5


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate STGT checkpoint.")
    p.add_argument("--data-root", type=str, default="runs/human36m_parsed")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seq-len", type=int, default=96)
    p.add_argument(
        "--window-stride",
        type=int,
        default=None,
        help="Temporal stride for evaluation windows. Default: checkpoint val_window_stride or seq_len.",
    )
    p.add_argument(
        "--raw-angle-window-norm",
        action="store_true",
        help="Enable per-window z-score even for raw_angles. Default keeps raw_angles unnormalized.",
    )
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--output", type=str, default=None)
    p.add_argument("--num-visualizations", type=int, default=5)
    p.add_argument("--vis-dir", type=str, default="runs/test_visualizations")
    p.add_argument(
        "--per-frame-comparison",
        action="store_true",
        default=True,
        help="If true, export frame-by-frame comparative figures (original vs reconstructed).",
    )
    p.add_argument(
        "--no-per-frame-comparison",
        dest="per_frame_comparison",
        action="store_false",
        help="Disable frame-by-frame comparative export.",
    )
    # Match `train.py` loss aggregation.
    p.add_argument("--w-rec", type=float, default=1.0)
    p.add_argument("--w-kcount", type=float, default=0.02)
    p.add_argument("--w-mkin", type=float, default=0.05)
    p.add_argument(
        "--arch",
        type=str,
        default="stgt",
        choices=["stgt", "stgt2", "stgt3", "stgt4", "stgt5"],
        help="Model architecture matching the checkpoint.",
    )
    return p.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        raise RuntimeError("CUDA requested but not available.")
    if device_arg == "mps":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        raise RuntimeError("MPS requested but not available.")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def detect_pose_representation(data_root: Path, split: str) -> str:
    split_path = data_root / f"{split}.npz"
    data = np.load(split_path, allow_pickle=True)
    if "pose_representation" in data.files:
        rep_arr = data["pose_representation"]
        if rep_arr.size > 0:
            return str(rep_arr.reshape(-1)[0])
    return "xyz"


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    ckpt_path = Path(args.checkpoint).expanduser().resolve()
    ckpt = torch.load(ckpt_path, map_location=device)

    data_root = Path(args.data_root).expanduser().resolve()
    rep = detect_pose_representation(data_root, args.split)
    poses, labels = load_split_npz(data_root, args.split)
    cfg = ckpt.get("config", {})
    stride = args.window_stride
    if stride is None:
        stride = int(cfg.get("val_window_stride", cfg.get("seq_len", args.seq_len)))
    stride = max(1, int(stride))
    normalize_windows = not (rep == "raw_angles" and not args.raw_angle_window_norm)
    dataset = MotionWindowDataset(
        poses,
        labels,
        seq_len=args.seq_len,
        stride=stride,
        normalize_windows=normalize_windows,
    )
    print(
        f"MotionWindowDataset: {len(dataset)} windows, stride={stride}, "
        f"seq_len={args.seq_len}, norm={normalize_windows}, rep={rep}"
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    num_joints = int(poses[0].shape[1])
    num_classes = int(ckpt["model"]["classifier.bias"].shape[0])
    hidden_dim = int(cfg.get("hidden_dim", 192))
    layers = int(cfg.get("layers", 2))
    num_heads = int(cfg.get("num_heads", 4))
    dropout = float(cfg.get("dropout", 0.1))
    num_keyframes = int(cfg.get("num_keyframes", 8))
    dt = float(cfg.get("dt", 1.0))
    min_center_distance = float(cfg.get("min_center_distance", 4.0))
    min_assignment_mass = float(cfg.get("min_assignment_mass", 0.02))
    dyn_acc_weight = float(cfg.get("dyn_acc_weight", 0.5))
    spatial_layers = int(cfg.get("spatial_layers", 2))

    if args.arch == "stgt":
        model = STGT(
            num_joints=num_joints,
            num_frames=args.seq_len,
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            num_transformer_layers=layers,
            num_heads=num_heads,
            dropout=dropout,
            num_keyframes=num_keyframes,
            dt=dt,
            min_center_distance=min_center_distance,
            min_assignment_mass=min_assignment_mass,
            dyn_acc_weight=dyn_acc_weight,
        ).to(device)
    elif args.arch == "stgt2":
        model = STGT2(
            num_joints=num_joints,
            num_frames=args.seq_len,
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            num_transformer_layers=layers,
            num_heads=num_heads,
            spatial_transformer_layers=spatial_layers,
            dropout=dropout,
            max_keyframes=num_keyframes,
            dt=dt,
            min_center_distance=min_center_distance,
            min_assignment_mass=min_assignment_mass,
            dyn_acc_weight=dyn_acc_weight,
        ).to(device)
    elif args.arch == "stgt3":
        model = STGT3(
            num_joints=num_joints,
            num_frames=args.seq_len,
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            num_transformer_layers=layers,
            num_heads=num_heads,
            spatial_transformer_layers=spatial_layers,
            dropout=dropout,
            max_keyframes=num_keyframes,
            dt=dt,
            min_center_distance=min_center_distance,
            min_assignment_mass=min_assignment_mass,
            dyn_acc_weight=dyn_acc_weight,
        ).to(device)
    elif args.arch == "stgt4":
        model = STGT4(
            num_joints=num_joints,
            num_frames=args.seq_len,
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            num_transformer_layers=layers,
            num_heads=num_heads,
            spatial_transformer_layers=spatial_layers,
            dropout=dropout,
            max_keyframes=num_keyframes,
            dt=dt,
            min_center_distance=min_center_distance,
            min_assignment_mass=min_assignment_mass,
            dyn_acc_weight=dyn_acc_weight,
        ).to(device)
    else:
        model = STGT5(
            num_joints=num_joints,
            num_frames=args.seq_len,
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            num_transformer_layers=layers,
            num_heads=num_heads,
            spatial_transformer_layers=spatial_layers,
            dropout=dropout,
            max_keyframes=num_keyframes,
            dt=dt,
            min_center_distance=min_center_distance,
            min_assignment_mass=min_assignment_mass,
            dyn_acc_weight=dyn_acc_weight,
        ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    total_loss = 0.0
    total = 0
    total_mpjpe = 0.0
    total_rec = 0.0
    total_kcount = 0.0
    total_mkin = 0.0
    vis_dir = Path(args.vis_dir).expanduser().resolve()
    vis_dir.mkdir(parents=True, exist_ok=True)
    viewer = Human36mDataView()
    saved = 0
    frame_figures_saved = 0
    sample_offset = 0
    keyframe_reports: list[dict[str, object]] = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            _ = y.to(device)
            logits, aux, recon = model(x, return_aux=True, return_reconstruction=True)
            loss = (
                args.w_rec * aux["rec_loss"]
                + args.w_kcount * aux["keyframe_count_loss"]
                + args.w_mkin * aux["motion_kinematic_loss"]
            )
            batch_size = int(x.size(0))
            total_loss += float(loss.item()) * batch_size
            total_mpjpe += float(aux["mpjpe"].detach().item()) * batch_size
            total_rec += float(aux["rec_loss"].detach().item()) * batch_size
            total_kcount += float(aux["keyframe_count_loss"].detach().item()) * batch_size
            total_mkin += float(aux["motion_kinematic_loss"].detach().item()) * batch_size
            total += batch_size

            if saved < args.num_visualizations:
                labels = y.detach().cpu().numpy().tolist()
                for i in range(batch_size):
                    if saved >= args.num_visualizations:
                        break
                    # IMPORTANT:
                    # For visual consistency with dataview_manual, use raw dataview
                    # sequence (with representation-aware conversion) instead of
                    # normalized dataloader tensors.
                    window_flat_idx = sample_offset + i
                    si, st = dataset.windows[window_flat_idx]
                    raw_pose = np.asarray(poses[si], dtype=np.float32)
                    chunk, _ = extract_temporal_window(
                        raw_pose, args.seq_len, start=st, crop_mode="first"
                    )
                    if normalize_windows:
                        win_np = normalize_window(chunk)
                    else:
                        win_np = chunk
                    win_tensor = torch.from_numpy(win_np).float().unsqueeze(0).to(device)
                    _, _, raw_recon = model(
                        win_tensor, return_aux=True, return_reconstruction=True
                    )
                    x_in = raw_recon["x_input"][0].detach().cpu().numpy()
                    x_out = raw_recon["x_recon"][0].detach().cpu().numpy()
                    key_centers = raw_recon["key_centers"][0].detach().cpu().numpy().tolist()
                    key_durations = raw_recon["key_durations"][0].detach().cpu().numpy().tolist()
                    keyframe_reports.append(
                        {
                            "sample_visualization_index": saved,
                            "window_index": int(window_flat_idx),
                            "sequence_index": int(si),
                            "window_start": int(st),
                            "label": int(labels[i]),
                            "keyframe_positions": key_centers,
                            "keyframe_durations": key_durations,
                        }
                    )
                    print(
                        f"[keyframes] sample={saved} seq={si} start={st} win_idx={window_flat_idx} "
                        f"positions={key_centers} durations={key_durations}"
                    )
                    if args.per_frame_comparison:
                        sample_dir = vis_dir / f"{args.split}_sample_{saved:03d}"
                        sample_dir.mkdir(parents=True, exist_ok=True)
                        seq_len = x_in.shape[0]
                        for t in range(seq_len):
                            out_path = sample_dir / f"{t:04d}.png"
                            viewer.view_comparative_frame(
                                frame_a=x_in[t],
                                frame_b=x_out[t],
                                output_path=out_path,
                                title=f"{args.split} sample={saved} seq={si} t={t} label={labels[i]}",
                                color_a="red",
                                color_b="blue",
                            )
                            frame_figures_saved += 1
                    saved += 1
            sample_offset += batch_size

    metrics = {
        "split": args.split,
        "num_windows": total,
        "window_stride": stride,
        "seq_len": args.seq_len,
        "pose_representation": rep,
        "window_normalized": bool(normalize_windows),
        "loss": total_loss / max(1, total),
        "mpjpe": total_mpjpe / max(1, total),
        "rec_loss": total_rec / max(1, total),
        "keyframe_count_loss": total_kcount / max(1, total),
        "motion_kinematic_loss": total_mkin / max(1, total),
        "num_visualizations_saved": saved,
        "num_frame_figures_saved": frame_figures_saved,
        "per_frame_comparison": args.per_frame_comparison,
        "visualization_dir": str(vis_dir),
        "keyframe_reports": keyframe_reports,
        "checkpoint": str(ckpt_path),
    }
    print(json.dumps(metrics, indent=2))

    if args.output:
        output_path = Path(args.output).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote metrics to {output_path}")


if __name__ == "__main__":
    main()
