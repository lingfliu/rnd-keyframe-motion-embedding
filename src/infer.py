from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from data_utils import MotionSplitDataset, load_split_npz
from model import STGT
from visualization import save_sequence_comparison_png


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run STGT inference and save visualizations.")
    p.add_argument("--data-root", type=str, default="runs/human36m_parsed")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    p.add_argument("--seq-len", type=int, default=96)
    p.add_argument("--index", type=int, default=0, help="Sample index within split.")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda", "mps"])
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


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)

    ckpt_path = Path(args.checkpoint).expanduser().resolve()
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt.get("config", {})

    poses, labels = load_split_npz(args.data_root, args.split)
    if len(labels) == 0:
        raise RuntimeError(f"Split '{args.split}' is empty in {args.data_root}.")

    idx = max(0, min(args.index, len(labels) - 1))
    dataset = MotionSplitDataset(poses, labels, seq_len=args.seq_len)
    x, y = dataset[idx]
    x = x.unsqueeze(0).to(device)  # [1, T, J, C]

    num_joints = int(poses[0].shape[1])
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
        dyn_loss = float(aux["dyn_loss"].detach().item())

    output_path = Path(args.output).expanduser().resolve()
    save_sequence_comparison_png(
        original=recon["x_input"][0].detach().cpu().numpy(),
        reconstructed=recon["x_recon"][0].detach().cpu().numpy(),
        output_path=output_path,
        title=f"{args.split} idx={idx} label={int(y.item())} pred={pred_class}",
    )

    metrics = {
        "split": args.split,
        "index": idx,
        "label": int(y.item()),
        "pred_class": pred_class,
        "mpjpe": mpjpe,
        "rec_loss": rec_loss,
        "dyn_loss": dyn_loss,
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
