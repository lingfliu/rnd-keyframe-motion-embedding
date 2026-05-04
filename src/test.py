from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data_utils import MotionSplitDataset, load_split_npz
from dataview import Human36mDataView
from model import STGT


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate STGT checkpoint.")
    p.add_argument("--data-root", type=str, default="runs/human36m_parsed")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seq-len", type=int, default=96)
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
    # Keep weights aligned with train.py for aggregated self-supervised loss reporting.
    p.add_argument("--w-rec", type=float, default=0.5)
    p.add_argument("--w-smooth", type=float, default=0.1)
    p.add_argument("--w-scale", type=float, default=0.1)
    p.add_argument("--w-dyn", type=float, default=0.2)
    p.add_argument("--w-cov", type=float, default=0.02)
    p.add_argument("--w-div", type=float, default=0.02)
    p.add_argument("--w-ent", type=float, default=0.01)
    p.add_argument("--w-col", type=float, default=0.05)
    p.add_argument(
        "--w-tcov",
        type=float,
        default=0.05,
    )
    p.add_argument("--w-end", type=float, default=0.05)
    p.add_argument("--w-cstatic", type=float, default=0.08)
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

    poses, labels = load_split_npz(args.data_root, args.split)
    dataset = MotionSplitDataset(poses, labels, seq_len=args.seq_len)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    num_joints = int(poses[0].shape[1])
    num_classes = int(ckpt["model"]["classifier.bias"].shape[0])
    cfg = ckpt.get("config", {})
    hidden_dim = int(cfg.get("hidden_dim", 192))
    layers = int(cfg.get("layers", 2))
    num_heads = int(cfg.get("num_heads", 4))
    dropout = float(cfg.get("dropout", 0.1))
    num_keyframes = int(cfg.get("num_keyframes", 8))
    dt = float(cfg.get("dt", 1.0))
    min_center_distance = float(cfg.get("min_center_distance", 4.0))
    min_assignment_mass = float(cfg.get("min_assignment_mass", 0.02))
    dyn_acc_weight = float(cfg.get("dyn_acc_weight", 0.5))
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
    model.load_state_dict(ckpt["model"])
    model.eval()

    total_loss = 0.0
    total = 0
    total_mpjpe = 0.0
    total_rec = 0.0
    total_dyn = 0.0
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
                + args.w_smooth * aux["smooth_loss"]
                + args.w_scale * aux["scale_loss"]
                + args.w_dyn * aux["dyn_loss"]
                + args.w_cov * aux["cov_loss"]
                + args.w_div * aux["div_loss"]
                + args.w_ent * aux["ent_loss"]
                + args.w_col * aux["col_loss"]
                + args.w_tcov * aux["temporal_coverage_loss"]
                + args.w_end * aux["endpoint_loss"]
                + args.w_cstatic * aux["coverage_static_loss"]
            )
            batch_size = int(x.size(0))
            total_loss += float(loss.item()) * batch_size
            total_mpjpe += float(aux["mpjpe"].detach().item()) * batch_size
            total_rec += float(aux["rec_loss"].detach().item()) * batch_size
            total_dyn += float(aux["dyn_loss"].detach().item()) * batch_size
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
                    global_idx = sample_offset + i
                    raw_seq = viewer.load_sequence_sample(
                        data_root=args.data_root,
                        split=args.split,
                        index=global_idx,
                        seq_len=args.seq_len,
                    )
                    raw_tensor = torch.from_numpy(raw_seq).unsqueeze(0).to(device)
                    _, _, raw_recon = model(
                        raw_tensor, return_aux=True, return_reconstruction=True
                    )
                    x_in = raw_recon["x_input"][0].detach().cpu().numpy()
                    x_out = raw_recon["x_recon"][0].detach().cpu().numpy()
                    key_centers = raw_recon["key_centers"][0].detach().cpu().numpy().tolist()
                    key_durations = raw_recon["key_durations"][0].detach().cpu().numpy().tolist()
                    keyframe_reports.append(
                        {
                            "sample_visualization_index": saved,
                            "sample_global_index": int(global_idx),
                            "label": int(labels[i]),
                            "keyframe_positions": key_centers,
                            "keyframe_durations": key_durations,
                        }
                    )
                    print(
                        f"[keyframes] sample={saved} global_idx={global_idx} "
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
                                title=f"{args.split} sample={saved} frame={t} label={labels[i]}",
                                color_a="red",
                                color_b="blue",
                            )
                            frame_figures_saved += 1
                    saved += 1
            sample_offset += batch_size

    metrics = {
        "split": args.split,
        "num_samples": total,
        "loss": total_loss / max(1, total),
        "mpjpe": total_mpjpe / max(1, total),
        "rec_loss": total_rec / max(1, total),
        "dyn_loss": total_dyn / max(1, total),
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
