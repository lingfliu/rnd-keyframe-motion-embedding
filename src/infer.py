from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data_utils import extract_temporal_window, load_split_npz, normalize_window
from model import STGT
from visualization import save_sequence_comparison_png


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run STGT inference and save visualizations.")
    p.add_argument("--data-root", type=str, default="runs/human36m_parsed")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    p.add_argument("--seq-len", type=int, default=96)
    p.add_argument(
        "--crop-mode",
        type=str,
        default="center",
        choices=["center", "first"],
        help="How to choose a window when clip length > seq_len (native sampling, no interpolation).",
    )
    p.add_argument(
        "--window-start",
        type=int,
        default=None,
        help="If set, temporal start index for the window (clamped). Overrides --crop-mode.",
    )
    p.add_argument("--index", type=int, default=0, help="Sample index within split.")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument(
        "--raw-angle-window-norm",
        action="store_true",
        help="Enable per-window z-score even for raw_angles. Default keeps raw_angles unnormalized.",
    )
    p.add_argument("--output", type=str, default="runs/infer_visualization.png")
    p.add_argument("--metrics-output", type=str, default="runs/infer_metrics.json")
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
    cfg = ckpt.get("config", {})

    data_root = Path(args.data_root).expanduser().resolve()
    rep = detect_pose_representation(data_root, args.split)
    poses, labels = load_split_npz(data_root, args.split)
    if len(labels) == 0:
        raise RuntimeError(f"Split '{args.split}' is empty in {args.data_root}.")

    idx = max(0, min(args.index, len(labels) - 1))
    pose = np.asarray(poses[idx], dtype=np.float32)
    chunk, used_start = extract_temporal_window(
        pose,
        args.seq_len,
        start=args.window_start,
        crop_mode=args.crop_mode,
    )
    normalize_input = not (rep == "raw_angles" and not args.raw_angle_window_norm)
    if normalize_input:
        x_np = normalize_window(chunk)
    else:
        x_np = chunk
    x = torch.from_numpy(x_np).unsqueeze(0).to(device)
    y = int(labels[idx])
    num_joints = int(chunk.shape[1])
    num_classes = int(ckpt["model"]["classifier.bias"].shape[0])
    model = STGT(
        num_joints=num_joints,
        num_frames=args.seq_len,
        num_classes=num_classes,
        hidden_dim=int(cfg.get("hidden_dim", 192)),
        num_transformer_layers=int(cfg.get("layers", 2)),
        num_heads=int(cfg.get("num_heads", 4)),
        dropout=float(cfg.get("dropout", 0.1)),
        num_keyframes=int(cfg.get("num_keyframes", 8)),
        dt=float(cfg.get("dt", 1.0)),
        min_center_distance=float(cfg.get("min_center_distance", 4.0)),
        min_assignment_mass=float(cfg.get("min_assignment_mass", 0.02)),
        dyn_acc_weight=float(cfg.get("dyn_acc_weight", 0.5)),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    with torch.no_grad():
        logits, aux, recon = model(x, return_aux=True, return_reconstruction=True)
        pred_class = int(logits.argmax(dim=1).item())
        mpjpe = float(aux["mpjpe"].detach().item())
        rec_loss = float(aux["rec_loss"].detach().item())
        kcount = float(aux["keyframe_count_loss"].detach().item())
        mkin = float(aux["motion_kinematic_loss"].detach().item())

    output_path = Path(args.output).expanduser().resolve()
    save_sequence_comparison_png(
        original=recon["x_input"][0].detach().cpu().numpy(),
        reconstructed=recon["x_recon"][0].detach().cpu().numpy(),
        output_path=output_path,
        title=f"{args.split} idx={idx} label={y} pred={pred_class}",
    )

    metrics = {
        "split": args.split,
        "index": idx,
        "label": y,
        "window_start": used_start,
        "seq_len": args.seq_len,
        "crop_mode": args.crop_mode,
        "pose_representation": rep,
        "window_normalized": bool(normalize_input),
        "pred_class": pred_class,
        "mpjpe": mpjpe,
        "rec_loss": rec_loss,
        "keyframe_count_loss": kcount,
        "motion_kinematic_loss": mkin,
        "checkpoint": str(ckpt_path),
        "visualization_png": str(output_path),
    }
    print(json.dumps(metrics, indent=2))

    metrics_path = Path(args.metrics_output).expanduser().resolve()
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote metrics to {metrics_path}")


if __name__ == "__main__":
    main()
