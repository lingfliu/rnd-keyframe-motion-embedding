from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data_utils import MotionWindowDataset, load_split_npz
from dataloader import Human36mLoader
from model import STGT, STGT2, STGT3, STGT4, STGT5


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train STGT / STGT2 / STGT3 / STGT4 on Human3.6M prepared splits."
    )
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
    p.add_argument(
        "--window-stride",
        type=int,
        default=None,
        help="Train: temporal stride between windows (native sampling; overlap = seq_len - stride). "
        "Default: floor(seq_len/2).",
    )
    p.add_argument(
        "--val-window-stride",
        type=int,
        default=None,
        help="Val: window stride. Default: seq_len (non-overlapping tiles along each clip).",
    )
    p.add_argument(
        "--raw-angle-window-norm",
        action="store_true",
        help="Enable per-window z-score even when pose_representation is raw_angles. "
        "Default keeps raw_angles in physical angle scale.",
    )
    p.add_argument("--hidden-dim", type=int, default=576)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--num-keyframes", type=int, default=8)
    p.add_argument("--dt", type=float, default=1.0)
    p.add_argument("--min-center-distance", type=float, default=4.0)
    p.add_argument("--min-assignment-mass", type=float, default=0.02)
    p.add_argument("--dyn-acc-weight", type=float, default=0.5)

    # Loss = w_rec * reconstruction + w_kcount * soft keyframe count + w_mkin * motion-weighted rho.
    p.add_argument("--w-rec", type=float, default=1.0, help="Weight of posture reconstruction (MSE).")
    p.add_argument(
        "--w-kcount",
        type=float,
        default=0.02,
        help="Weight for keyframe_count_loss: STGT2/STGT3 soft mass; STGT mean(sum slot confidence).",
    )
    p.add_argument(
        "--w-mkin",
        type=float,
        default=0.05,
        help="Weight: motion intensity (||Δx||) weighted mean(rho) — encourages kinematic mass on dynamic frames.",
    )
    p.add_argument(
        "--w-fk",
        type=float,
        default=1.0,
        help="Weight of FK-spatial MSE loss (XYZ space, for raw_angles inputs).",
    )
    p.add_argument(
        "--w-inflect-salience",
        type=float,
        default=0.0,
        help="If >0: MSE(inflection_score, stop-grad motion salience from input |Δx|) so InflectionNet trains "
        "without backprop through discrete NMS/key_idx.",
    )
    p.add_argument(
        "--arch",
        type=str,
        default="stgt",
        choices=["stgt", "stgt2", "stgt3", "stgt4", "stgt5"],
        help="Model architecture: stgt (V1), stgt2 (V2), stgt3 (Inflection-gated joint decoder), "
        "stgt4 (soft key decision + frame-wise cosine).",
    )
    p.add_argument(
        "--spatial-layers",
        type=int,
        default=2,
        help="STGT2 / STGT3 / STGT4: number of joint-axis TransformerEncoder layers.",
    )
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--resume", type=str, default=None)
    return p.parse_args()


def training_loss(aux: dict, args: argparse.Namespace) -> torch.Tensor:
    loss = (
        args.w_rec * aux["rec_loss"]
        + args.w_kcount * aux["keyframe_count_loss"]
        + args.w_mkin * aux["motion_kinematic_loss"]
    )
    if "fk_spatial_mse" in aux:
        loss = loss + args.w_fk * aux["fk_spatial_mse"]
    return loss


def inflection_salience_align_loss(
    inflection_score: torch.Tensor,
    x: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Self-supervised signal for InflectionNet: score each frame by motion magnitude (no grad through NMS).
    Target is per-batch max-normalized mean joint speed; prediction is inflection_score in [0,1].
    """
    if x.size(1) < 2:
        return inflection_score.new_zeros(())
    v = x[:, 1:] - x[:, :-1]
    spd = v.norm(dim=-1).mean(dim=-1)
    sal = F.pad(spd, (1, 0), mode="constant", value=0.0)
    sal = sal / (sal.amax(dim=1, keepdim=True).clamp_min(eps))
    return F.mse_loss(inflection_score, sal.detach())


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
    total_kc = 0.0
    total_mkin = 0.0
    total_infl_align = 0.0
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device)
            _, aux = model(x, return_aux=True)
            align = inflection_salience_align_loss(aux["inflection_score"], x)
            loss = training_loss(aux, args) + float(args.w_inflect_salience) * align
            batch_size = int(x.size(0))
            total_loss += float(loss.item()) * batch_size
            total_mpjpe += float(aux["mpjpe"].detach().item()) * batch_size
            total_rec += float(aux["rec_loss"].detach().item()) * batch_size
            total_kc += float(aux["keyframe_count_loss"].detach().item()) * batch_size
            total_mkin += float(aux["motion_kinematic_loss"].detach().item()) * batch_size
            total_infl_align += float(align.item()) * batch_size
            total += batch_size
    if total == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    return (
        total_loss / total,
        total_mpjpe / total,
        total_rec / total,
        total_kc / total,
        total_mkin / total,
        total_infl_align / total,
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

    # Training: overlapped contiguous slices at native frame rate (no temporal resampling).
    train_stride = (
        int(args.window_stride)
        if args.window_stride is not None
        else max(1, int(args.seq_len) // 2)
    )
    val_stride = (
        int(args.val_window_stride)
        if args.val_window_stride is not None
        else int(args.seq_len)
    )

    train_norm = not (train_rep == "raw_angles" and not args.raw_angle_window_norm)
    val_norm = not (val_rep == "raw_angles" and not args.raw_angle_window_norm)
    train_set = MotionWindowDataset(
        train_poses,
        train_labels,
        seq_len=args.seq_len,
        stride=train_stride,
        normalize_windows=train_norm,
    )
    val_set = MotionWindowDataset(
        val_poses,
        val_labels,
        seq_len=args.seq_len,
        stride=val_stride,
        normalize_windows=val_norm,
    )
    if len(train_set) == 0:
        raise RuntimeError(
            "MotionWindowDataset is empty (no valid windows). Check train split poses and seq_len."
        )
    if len(val_set) == 0:
        raise RuntimeError("MotionWindowDataset (val) is empty. Check val poses and seq_len.")

    print(
        f"Windows: train={len(train_set)} (stride={train_stride}, norm={train_norm}), "
        f"val={len(val_set)} (stride={val_stride}, norm={val_norm})"
    )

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
    # Self-supervised objective: labels do not enter the loss; num_classes only sizes the optional logits head.
    num_classes = int(torch.as_tensor(train_labels).max().item()) + 1
    if args.arch == "stgt2":
        model = STGT2(
            num_joints=num_joints,
            num_frames=args.seq_len,
            num_classes=num_classes,
            hidden_dim=args.hidden_dim,
            num_transformer_layers=args.layers,
            num_heads=args.num_heads,
            spatial_transformer_layers=args.spatial_layers,
            dropout=args.dropout,
            max_keyframes=args.num_keyframes,
            dt=args.dt,
            min_center_distance=args.min_center_distance,
            min_assignment_mass=args.min_assignment_mass,
            dyn_acc_weight=args.dyn_acc_weight,
        ).to(device)
    elif args.arch == "stgt3":
        model = STGT3(
            num_joints=num_joints,
            num_frames=args.seq_len,
            num_classes=num_classes,
            hidden_dim=args.hidden_dim,
            num_transformer_layers=args.layers,
            num_heads=args.num_heads,
            spatial_transformer_layers=args.spatial_layers,
            dropout=args.dropout,
            max_keyframes=args.num_keyframes,
            dt=args.dt,
            min_center_distance=args.min_center_distance,
            min_assignment_mass=args.min_assignment_mass,
            dyn_acc_weight=args.dyn_acc_weight,
        ).to(device)
    elif args.arch == "stgt4":
        model = STGT4(
            num_joints=num_joints,
            num_frames=args.seq_len,
            num_classes=num_classes,
            hidden_dim=args.hidden_dim,
            num_transformer_layers=args.layers,
            num_heads=args.num_heads,
            spatial_transformer_layers=args.spatial_layers,
            dropout=args.dropout,
            max_keyframes=args.num_keyframes,
            dt=args.dt,
            min_center_distance=args.min_center_distance,
            min_assignment_mass=args.min_assignment_mass,
            dyn_acc_weight=args.dyn_acc_weight,
        ).to(device)
    elif args.arch == "stgt5":
        model = STGT5(
            num_joints=num_joints,
            num_frames=args.seq_len,
            num_classes=num_classes,
            hidden_dim=args.hidden_dim,
            num_transformer_layers=args.layers,
            num_heads=args.num_heads,
            spatial_transformer_layers=args.spatial_layers,
            dropout=args.dropout,
            max_keyframes=args.num_keyframes,
            dt=args.dt,
            min_center_distance=args.min_center_distance,
            min_assignment_mass=args.min_assignment_mass,
            dyn_acc_weight=args.dyn_acc_weight,
        ).to(device)
    else:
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
            train_inflect_align_sum = 0.0
            aux_sum = {
                "avg_gate": 0.0,
                "avg_key_score": 0.0,
                "avg_inflection_score": 0.0,
                "inflection_sparsity": 0.0,
                "first_key_confidence": 0.0,
                "first_key_duration": 0.0,
                "avg_center_distance": 0.0,
                "min_center_distance": 0.0,
                "train_kcount": 0.0,
                "train_mkin": 0.0,
            }

            num_train_batches = len(train_loader)
            for batch_idx, (x, _) in enumerate(train_loader, start=1):
                x = x.to(device)
                optimizer.zero_grad()
                _, aux = model(x, return_aux=True)
                align = inflection_salience_align_loss(aux["inflection_score"], x)
                loss = training_loss(aux, args) + float(args.w_inflect_salience) * align
                loss.backward()
                optimizer.step()

                print(
                    f"epoch={epoch} batch={batch_idx}/{num_train_batches} loss={loss.item():.6f}",
                    flush=True,
                )

                batch_size = int(x.size(0))
                train_loss_sum += float(loss.item()) * batch_size
                train_inflect_align_sum += float(align.detach().item()) * batch_size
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
                aux_sum["train_kcount"] += float(aux["keyframe_count_loss"].detach().item()) * batch_size
                aux_sum["train_mkin"] += float(aux["motion_kinematic_loss"].detach().item()) * batch_size

            train_loss = train_loss_sum / max(1, train_total)
            train_mpjpe = train_mpjpe_sum / max(1, train_total)
            (
                val_loss,
                val_mpjpe,
                val_rec_loss,
                val_kcount,
                val_mkin,
                val_inflect_align,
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
            train_kcount = aux_sum["train_kcount"] / max(1, train_total)
            train_mkin = aux_sum["train_mkin"] / max(1, train_total)
            train_inflect_align = train_inflect_align_sum / max(1, train_total)

            metrics = {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_mpjpe": train_mpjpe,
                "w_inflect_salience": float(args.w_inflect_salience),
                "train_inflect_salience_mse": train_inflect_align,
                "val_inflect_salience_mse": val_inflect_align,
                "val_loss": val_loss,
                "val_mpjpe": val_mpjpe,
                "val_rec_loss": val_rec_loss,
                "train_kcount_loss": train_kcount,
                "val_kcount_loss": val_kcount,
                "train_mkin_loss": train_mkin,
                "val_mkin_loss": val_mkin,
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
                f"infl_sal_mse_tr={train_inflect_align:.4f} infl_sal_mse_val={val_inflect_align:.4f} "
                f"val_loss={val_loss:.4f} val_mpjpe={val_mpjpe:.4f} "
                f"val_rec={val_rec_loss:.4f} kcount_tr={train_kcount:.4f} kcount_val={val_kcount:.4f} "
                f"mkin_tr={train_mkin:.4f} mkin_val={val_mkin:.4f} "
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
