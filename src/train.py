from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data_utils import MotionSplitDataset, load_split_npz
from dataloader import Human36mLoader
from model import STGT


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train STGT on Human3.6M prepared splits.")
    p.add_argument("--data-root", type=str, default="runs/human36m_parsed")
    p.add_argument(
        "--source",
        type=str,
        default=None,
        help="Optional consolidated input npz/dir. If given, generate split files first.",
    )
    p.add_argument("--run-dir", type=str, default="runs/src_train")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seq-len", type=int, default=96)
    p.add_argument("--hidden-dim", type=int, default=576)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--num-keyframes", type=int, default=8)
    p.add_argument("--dt", type=float, default=1.0)
    p.add_argument("--min-center-distance", type=float, default=4.0)
    p.add_argument("--min-assignment-mass", type=float, default=0.02)
    p.add_argument("--dyn-acc-weight", type=float, default=0.5)

    # Auxiliary loss weights for kinematic reconstruction design.
    p.add_argument("--w-rec", type=float, default=0.5, help="Weight of posture reconstruction loss.")
    p.add_argument("--w-smooth", type=float, default=0.1, help="Weight of temporal smoothness loss.")
    p.add_argument("--w-scale", type=float, default=0.1, help="Weight of displacement scale preservation loss.")
    p.add_argument("--w-dyn", type=float, default=0.2, help="Weight of velocity/acceleration consistency loss.")
    p.add_argument("--w-cov", type=float, default=0.02, help="Weight of key-frame coverage regularizer.")
    p.add_argument("--w-div", type=float, default=0.02, help="Weight of key-frame diversity regularizer.")
    p.add_argument("--w-ent", type=float, default=0.01, help="Weight of assignment entropy regularizer.")
    p.add_argument("--w-col", type=float, default=0.05, help="Weight of key-frame collision penalty.")
    p.add_argument(
        "--w-tcov",
        type=float,
        default=0.05,
        help="Weight of temporal center coverage regularizer.",
    )
    p.add_argument(
        "--w-end",
        type=float,
        default=0.05,
        help="Weight of endpoint coverage regularizer for first/last keyframes.",
    )
    p.add_argument(
        "--w-cstatic",
        type=float,
        default=0.08,
        help="Weight: when ρ→1 discourage local motion (∆x_hat) vs posture-only steps.",
    )
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--resume", type=str, default=None)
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


def evaluate(
    model, loader, device: torch.device, args: argparse.Namespace
) -> tuple[float, float, float, float, float, float]:
    model.eval()
    total_loss = 0.0
    total = 0
    total_mpjpe = 0.0
    total_rec = 0.0
    total_dyn = 0.0
    total_tcov = 0.0
    total_end = 0.0
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device)
            logits, aux = model(x, return_aux=True)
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
            total_tcov += float(aux["temporal_coverage_loss"].detach().item()) * batch_size
            total_end += float(aux["endpoint_loss"].detach().item()) * batch_size
            total += batch_size
    if total == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    return (
        total_loss / total,
        total_mpjpe / total,
        total_rec / total,
        total_dyn / total,
        total_tcov / total,
        total_end / total,
    )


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
    data_root = Path(args.data_root).expanduser().resolve()
    run_dir = Path(args.run_dir).expanduser().resolve()
    ckpt_dir = run_dir / "checkpoints"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if args.source is not None:
        loader = Human36mLoader()
        loader.load(src_dir=args.source, dst_dir=str(data_root))

    train_poses, train_labels = load_split_npz(data_root, "train")
    val_poses, val_labels = load_split_npz(data_root, "val")
    train_rep = detect_pose_representation(data_root, "train")
    val_rep = detect_pose_representation(data_root, "val")
    print(f"Detected representation: train={train_rep}, val={val_rep}")

    # Keep raw angle sequences as training input when representation is raw_angles.
    # STGT still uses corrected skeleton connections for graph adjacency.

    train_set = MotionSplitDataset(train_poses, train_labels, seq_len=args.seq_len)
    val_set = MotionSplitDataset(val_poses, val_labels, seq_len=args.seq_len)

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    sample_shape = train_poses[0].shape
    num_joints = int(sample_shape[1])
    num_classes = int(torch.as_tensor(train_labels).max().item()) + 1
    model = STGT(
        num_joints=num_joints,
        num_frames=args.seq_len,
        num_classes=num_classes,
        hidden_dim=args.hidden_dim,
        num_transformer_layers=args.layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
        num_keyframes=args.num_keyframes,
        dt=args.dt,
        min_center_distance=args.min_center_distance,
        min_assignment_mass=args.min_assignment_mass,
        dyn_acc_weight=args.dyn_acc_weight,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    start_epoch = 1
    best_val_mpjpe = float("inf")
    if args.resume:
        resume_path = Path(args.resume).expanduser().resolve()
        ckpt = torch.load(resume_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_mpjpe = float(ckpt.get("best_val_mpjpe", best_val_mpjpe))

    metrics_path = run_dir / "metrics.jsonl"
    with metrics_path.open("a", encoding="utf-8") as f:
        for epoch in range(start_epoch, args.epochs + 1):
            model.train()
            train_loss_sum = 0.0
            train_total = 0
            train_mpjpe_sum = 0.0
            aux_sum = {
                "avg_gate": 0.0,
                "avg_key_score": 0.0,
                "avg_inflection_score": 0.0,
                "inflection_sparsity": 0.0,
                "first_key_confidence": 0.0,
                "first_key_duration": 0.0,
                "avg_center_distance": 0.0,
                "min_center_distance": 0.0,
                "train_tcov_loss": 0.0,
                "train_end_loss": 0.0,
            }

            for x, _ in train_loader:
                x = x.to(device)
                optimizer.zero_grad()
                logits, aux = model(x, return_aux=True)
                # Combine task loss and kinematic design auxiliary losses.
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
                loss.backward()
                optimizer.step()

                batch_size = int(x.size(0))
                train_loss_sum += float(loss.item()) * batch_size
                train_mpjpe_sum += float(aux["mpjpe"].detach().item()) * batch_size
                train_total += batch_size
                aux_sum["avg_gate"] += float(aux["avg_gate"].detach().item()) * batch_size
                aux_sum["avg_key_score"] += float(aux["avg_key_score"].detach().item()) * batch_size
                aux_sum["avg_inflection_score"] += float(
                    aux["avg_inflection_score"].detach().item()
                ) * batch_size
                aux_sum["inflection_sparsity"] += float(
                    aux["inflection_sparsity"].detach().item()
                ) * batch_size
                aux_sum["first_key_confidence"] += float(
                    aux["first_key_confidence"].detach().item()
                ) * batch_size
                aux_sum["first_key_duration"] += float(
                    aux["first_key_duration"].detach().item()
                ) * batch_size
                aux_sum["avg_center_distance"] += float(aux["avg_center_distance"].detach().item()) * batch_size
                aux_sum["min_center_distance"] += float(aux["min_center_distance"].detach().item()) * batch_size
                aux_sum["train_tcov_loss"] += float(aux["temporal_coverage_loss"].detach().item()) * batch_size
                aux_sum["train_end_loss"] += float(aux["endpoint_loss"].detach().item()) * batch_size

            train_loss = train_loss_sum / max(1, train_total)
            train_mpjpe = train_mpjpe_sum / max(1, train_total)
            (
                val_loss,
                val_mpjpe,
                val_rec_loss,
                val_dyn_loss,
                val_tcov_loss,
                val_end_loss,
            ) = evaluate(
                model, val_loader, device, args
            )
            avg_gate = aux_sum["avg_gate"] / max(1, train_total)
            avg_key_score = aux_sum["avg_key_score"] / max(1, train_total)
            avg_inflection_score = aux_sum["avg_inflection_score"] / max(1, train_total)
            inflection_sparsity = aux_sum["inflection_sparsity"] / max(1, train_total)
            first_key_confidence = aux_sum["first_key_confidence"] / max(1, train_total)
            first_key_duration = aux_sum["first_key_duration"] / max(1, train_total)
            avg_center_distance = aux_sum["avg_center_distance"] / max(1, train_total)
            min_center_distance = aux_sum["min_center_distance"] / max(1, train_total)
            train_tcov_loss = aux_sum["train_tcov_loss"] / max(1, train_total)
            train_end_loss = aux_sum["train_end_loss"] / max(1, train_total)

            metrics = {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_mpjpe": train_mpjpe,
                "val_loss": val_loss,
                "val_mpjpe": val_mpjpe,
                "val_rec_loss": val_rec_loss,
                "val_dyn_loss": val_dyn_loss,
                "train_tcov_loss": train_tcov_loss,
                "train_end_loss": train_end_loss,
                "val_tcov_loss": val_tcov_loss,
                "val_end_loss": val_end_loss,
                "avg_gate": avg_gate,
                "avg_key_score": avg_key_score,
                "avg_inflection_score": avg_inflection_score,
                "inflection_sparsity": inflection_sparsity,
                "first_key_confidence": first_key_confidence,
                "first_key_duration": first_key_duration,
                "avg_center_distance": avg_center_distance,
                "min_center_distance": min_center_distance,
            }
            f.write(json.dumps(metrics) + "\n")
            f.flush()
            print(
                f"epoch={epoch} train_loss={train_loss:.4f} train_mpjpe={train_mpjpe:.4f} "
                f"val_loss={val_loss:.4f} val_mpjpe={val_mpjpe:.4f} "
                f"val_rec={val_rec_loss:.4f} val_dyn={val_dyn_loss:.4f} "
                f"train_tcov={train_tcov_loss:.4f} train_end={train_end_loss:.4f} "
                f"val_tcov={val_tcov_loss:.4f} val_end={val_end_loss:.4f} "
                f"gate={avg_gate:.4f} key_score={avg_key_score:.4f} "
                f"infl={avg_inflection_score:.4f} infl_sp={inflection_sparsity:.4f} "
                f"first_conf={first_key_confidence:.4f} first_dur={first_key_duration:.4f} "
                f"center_dist={avg_center_distance:.4f} min_center_dist={min_center_distance:.4f}"
            )

            state = {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "best_val_mpjpe": min(best_val_mpjpe, val_mpjpe),
                "config": vars(args),
            }
            torch.save(state, ckpt_dir / "last.pt")
            if val_mpjpe < best_val_mpjpe:
                best_val_mpjpe = val_mpjpe
                torch.save(state, ckpt_dir / "best.pt")

    print(f"Training completed. Artifacts saved to: {run_dir}")


if __name__ == "__main__":
    main()
