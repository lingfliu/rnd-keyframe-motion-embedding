"""Train KFNetV6 on Human3.6M windowed splits.

Run from the repo root:

    PYTHONPATH=src python -m kf_v6.train --data-root runs/human36m_parsed --run-dir runs/kf_v6
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import numpy as np
import torch
from torch.utils.data import DataLoader

from data_utils import MotionWindowDataset, load_split_npz
from dataloader import Human36mLoader
from kf_v6.device import resolve_device
from kf_v6.losses import training_loss
from kf_v6.model import KFNetV6


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train KFNetV6 keyframe detector.")
    p.add_argument("--data-root", type=str, default="runs/human36m_parsed")
    p.add_argument(
        "--from-videopose",
        type=str,
        default=None,
        help="VideoPose3D/HyperDiff data_3d_h36m.npz (or its parent dir). "
        "Writes xyz splits into --data-root before training.",
    )
    p.add_argument(
        "--source",
        type=str,
        default=None,
        help="Optional consolidated input npz/dir. If given, generate split files first.",
    )
    p.add_argument("--run-dir", type=str, default="runs/kf_v6")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seq-len", type=int, default=96)
    p.add_argument(
        "--window-stride",
        type=int,
        default=None,
        help="Train window stride. Default: floor(seq_len/2).",
    )
    p.add_argument(
        "--val-window-stride",
        type=int,
        default=None,
        help="Val window stride. Default: seq_len (non-overlapping).",
    )
    p.add_argument(
        "--raw-angle-window-norm",
        action="store_true",
        help="Per-window z-score even for raw_angles. Default keeps physical angle scale.",
    )
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--layers", type=int, default=1)
    p.add_argument("--spatial-layers", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--dt", type=float, default=1.0)
    p.add_argument("--dyn-acc-weight", type=float, default=0.25)
    p.add_argument("--min-duration", type=float, default=2.0)
    p.add_argument("--seed-duration", type=float, default=2.0)
    p.add_argument("--seed-weight", type=float, default=1.0)
    p.add_argument("--rate-min", type=float, default=0.03)
    p.add_argument("--rate-max", type=float, default=0.22)
    p.add_argument("--intensity-ref", type=float, default=8.0)
    p.add_argument("--rec-ref", type=float, default=50.0)
    p.add_argument("--endpoint-floor", type=float, default=0.05)
    p.add_argument("--interp-min-gap", type=int, default=12)
    p.add_argument("--copy-tau", type=float, default=0.08)
    p.add_argument("--slot-tau", type=float, default=0.55)
    p.add_argument("--slot-min-gap", type=float, default=12.0)
    p.add_argument("--slot-edge-margin", type=float, default=12.0)
    p.add_argument("--nearest-tau", type=float, default=1.0)
    p.add_argument("--num-slots", type=int, default=4)
    p.add_argument("--match-delta", type=float, default=8.0)
    p.add_argument("--lambda-fp", type=float, default=1.0)
    p.add_argument("--lambda-fn", type=float, default=1.0)
    p.add_argument("--max-event-peaks", type=int, default=12)
    p.add_argument("--event-edge", type=int, default=4)
    p.add_argument("--event-peak-gap", type=int, default=8)
    p.add_argument("--sinkhorn-iters", type=int, default=12)
    p.add_argument("--match-temp", type=float, default=0.25)
    p.add_argument("--use-thresh", type=float, default=0.5)
    p.add_argument(
        "--detach-slot-recon",
        action="store_true",
        default=True,
        help="Stop-grad slot attention in the interpolator so rec cannot move keys.",
    )
    p.add_argument(
        "--no-detach-slot-recon",
        dest="detach_slot_recon",
        action="store_false",
        help="Let reconstruction gradients flow into slot placement.",
    )
    p.add_argument(
        "--checkpoint-metric",
        type=str,
        default="mpjpe",
        choices=["mpjpe", "slot_energy", "slot_loss", "event_f1"],
        help="Quantity that writes checkpoints/best.pt. slot_energy and event_f1 are higher-is-better.",
    )
    p.add_argument(
        "--no-root-translation",
        action="store_true",
        help="Treat joint 0 as an angle joint rather than a window-relative translation.",
    )
    p.add_argument(
        "--no-circular-angles",
        action="store_true",
        help="Disable wrap-aware diffs / chord loss (use if inputs are Cartesian).",
    )

    p.add_argument("--w-rec", type=float, default=1.0)
    p.add_argument("--w-dyn", type=float, default=0.25)
    p.add_argument("--w-rate", type=float, default=2.0)
    p.add_argument("--w-place", type=float, default=0.15)
    p.add_argument("--w-dur", type=float, default=0.0)
    p.add_argument("--w-mkin", type=float, default=0.2)
    p.add_argument("--w-sparse", type=float, default=0.8)
    p.add_argument("--w-slot", type=float, default=0.1)
    p.add_argument("--w-bias", type=float, default=0.0)

    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--resume", type=str, default=None)
    return p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_arg_parser().parse_args(argv)


def default_train_args() -> argparse.Namespace:
    return build_arg_parser().parse_args([])


def loss_weights(args: argparse.Namespace) -> dict[str, float]:
    return {
        "w_rec": float(args.w_rec),
        "w_dyn": float(args.w_dyn),
        "w_rate": float(args.w_rate),
        "w_place": float(args.w_place),
        "w_dur": float(args.w_dur),
        "w_mkin": float(args.w_mkin),
        "w_sparse": float(args.w_sparse),
        "w_slot": float(args.w_slot),
        "w_bias": float(args.w_bias),
    }


def detect_pose_representation(data_root: Path, split: str) -> str:
    split_path = data_root / f"{split}.npz"
    data = np.load(split_path, allow_pickle=True)
    if "pose_representation" in data.files:
        rep_arr = data["pose_representation"]
        if rep_arr.size > 0:
            return str(rep_arr.reshape(-1)[0])
    return "xyz"


def build_model(num_joints: int, args: argparse.Namespace, circular_angles: bool) -> KFNetV6:
    return KFNetV6(
        num_joints=num_joints,
        num_frames=args.seq_len,
        hidden_dim=args.hidden_dim,
        num_transformer_layers=args.layers,
        num_heads=args.num_heads,
        spatial_transformer_layers=args.spatial_layers,
        dropout=args.dropout,
        dt=args.dt,
        dyn_acc_weight=args.dyn_acc_weight,
        min_duration=args.min_duration,
        seed_duration=args.seed_duration,
        seed_weight=args.seed_weight,
        rate_min=args.rate_min,
        rate_max=args.rate_max,
        intensity_ref=args.intensity_ref,
        rec_ref=args.rec_ref,
        endpoint_floor=args.endpoint_floor,
        interp_min_gap=args.interp_min_gap,
        copy_tau=args.copy_tau,
        slot_tau=args.slot_tau,
        slot_min_gap=args.slot_min_gap,
        slot_edge_margin=args.slot_edge_margin,
        nearest_tau=args.nearest_tau,
        num_slots=args.num_slots,
        detach_slot_recon=args.detach_slot_recon,
        match_delta=args.match_delta,
        lambda_fp=args.lambda_fp,
        lambda_fn=args.lambda_fn,
        max_event_peaks=args.max_event_peaks,
        event_edge=args.event_edge,
        event_peak_gap=args.event_peak_gap,
        sinkhorn_iters=args.sinkhorn_iters,
        match_temp=args.match_temp,
        use_thresh=args.use_thresh,
        root_is_translation=not args.no_root_translation,
        circular_angles=circular_angles,
    )


def evaluate(
    model: KFNetV6,
    loader: DataLoader,
    device: torch.device,
    weights: dict[str, float],
) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {}
    n = 0
    keys = (
        "loss",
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
        "inflection_sparsity",
    )
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device)
            _, aux = model(x, return_aux=True)
            loss = training_loss(aux, weights)
            bs = int(x.size(0))
            n += bs
            bucket = {"loss": float(loss.item())}
            for k in keys[1:]:
                bucket[k] = float(aux[k].detach().item())
            for k, v in bucket.items():
                totals[k] = totals.get(k, 0.0) + v * bs
    if n == 0:
        return {k: 0.0 for k in keys}
    return {k: totals[k] / n for k in keys}


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    data_root = Path(args.data_root).expanduser().resolve()
    run_dir = Path(args.run_dir).expanduser().resolve()
    ckpt_dir = run_dir / "checkpoints"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if args.from_videopose is not None:
        from kf_v6.dataloader.from_videopose import write_xyz_splits

        summary = write_xyz_splits(args.from_videopose, data_root)
        print(f"Imported VideoPose3D xyz → {data_root}")
        print(
            "  "
            + ", ".join(
                f"{k}={v['n_sequences']} seq / {v['n_frames']} frames"
                for k, v in summary["splits"].items()
            )
        )
    elif args.source is not None:
        loader = Human36mLoader()
        loader.load(src_dir=args.source, dst_dir=str(data_root))

    train_poses, train_labels = load_split_npz(data_root, "train")
    val_poses, val_labels = load_split_npz(data_root, "val")
    train_rep = detect_pose_representation(data_root, "train")
    val_rep = detect_pose_representation(data_root, "val")
    print(f"Detected representation: train={train_rep}, val={val_rep}")
    circular_angles = (train_rep == "raw_angles") and (not args.no_circular_angles)
    if train_rep == "xyz":
        print(
            "Cartesian xyz: match used slot times to event peaks (rec detached); "
            "Kmax is a cap, unused slots are idle; window z-score off."
        )
    elif train_rep != "raw_angles":
        print(
            "Warning: KFNetV6 is designed for angle-space or xyz inputs "
            f"(got train={train_rep}). Pass --no-circular-angles if this is Cartesian."
        )

    train_stride = (
        int(args.window_stride) if args.window_stride is not None else max(1, int(args.seq_len) // 2)
    )
    val_stride = (
        int(args.val_window_stride) if args.val_window_stride is not None else int(args.seq_len)
    )
    keep_physical = train_rep in ("raw_angles", "xyz") and (not args.raw_angle_window_norm)
    train_norm = not keep_physical
    val_norm = not (val_rep in ("raw_angles", "xyz") and (not args.raw_angle_window_norm))

    train_set = MotionWindowDataset(
        train_poses, train_labels, seq_len=args.seq_len, stride=train_stride, normalize_windows=train_norm
    )
    val_set = MotionWindowDataset(
        val_poses, val_labels, seq_len=args.seq_len, stride=val_stride, normalize_windows=val_norm
    )
    if len(train_set) == 0:
        raise RuntimeError("MotionWindowDataset is empty. Check train split poses and seq_len.")
    if len(val_set) == 0:
        raise RuntimeError("MotionWindowDataset (val) is empty. Check val poses and seq_len.")
    print(
        f"Windows: train={len(train_set)} (stride={train_stride}, norm={train_norm}), "
        f"val={len(val_set)} (stride={val_stride}, norm={val_norm}), circular={circular_angles}"
    )

    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers
    )
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )

    num_joints = int(train_poses[0].shape[1])
    model = build_model(num_joints, args, circular_angles).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    weights = loss_weights(args)

    start_epoch = 1
    ckpt_metric = str(args.checkpoint_metric)
    higher_is_better = ckpt_metric in ("slot_energy", "event_f1")
    best_val_score = float("-inf") if higher_is_better else float("inf")
    best_val_mpjpe = float("inf")
    if args.resume:
        resume_path = Path(args.resume).expanduser().resolve()
        ckpt = torch.load(resume_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_mpjpe = float(ckpt.get("best_val_mpjpe", best_val_mpjpe))
        best_val_score = float(ckpt.get("best_val_score", best_val_score))

    metrics_path = run_dir / "metrics.jsonl"
    log_keys = (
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
        "inflection_sparsity",
        "avg_coverage",
        "placement_entropy",
    )

    with metrics_path.open("a", encoding="utf-8") as f:
        for epoch in range(start_epoch, args.epochs + 1):
            model.train()
            train_sum: dict[str, float] = {"loss": 0.0}
            train_n = 0
            num_train_batches = len(train_loader)
            epoch_t0 = time.time()
            for batch_idx, (x, _) in enumerate(train_loader, start=1):
                x = x.to(device)
                optimizer.zero_grad()
                _, aux = model(x, return_aux=True)
                loss = training_loss(aux, weights)
                loss.backward()
                if float(args.grad_clip) > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
                optimizer.step()

                if batch_idx == 1 or batch_idx == num_train_batches or batch_idx % 50 == 0:
                    print(
                        f"epoch={epoch} batch={batch_idx}/{num_train_batches} loss={loss.item():.6f}",
                        flush=True,
                    )
                bs = int(x.size(0))
                train_n += bs
                train_sum["loss"] += float(loss.item()) * bs
                for k in log_keys:
                    train_sum[k] = train_sum.get(k, 0.0) + float(aux[k].detach().item()) * bs

            train_avg = {k: v / max(1, train_n) for k, v in train_sum.items()}
            val_avg = evaluate(model, val_loader, device, weights)
            epoch_seconds = time.time() - epoch_t0

            metrics = {
                "epoch": epoch,
                "epoch_seconds": epoch_seconds,
                **{f"train_{k}": v for k, v in train_avg.items()},
                **{f"val_{k}": v for k, v in val_avg.items()},
            }
            f.write(json.dumps(metrics) + "\n")
            f.flush()
            print(
                f"epoch={epoch} train_loss={train_avg['loss']:.4f} "
                f"val_loss={val_avg['loss']:.4f} "
                f"f1={val_avg['event_f1']:.3f} prec={val_avg['event_prec']:.3f} "
                f"rec={val_avg['event_hit']:.3f} event_d={val_avg['event_dist']:.2f} "
                f"fp={val_avg['match_fp']:.3f} fn={val_avg['match_fn']:.3f} "
                f"n_peaks={val_avg['n_event_peaks']:.2f} used={val_avg['n_used_slots']:.2f} "
                f"hard_keys={val_avg['n_hard_keys']:.2f} border={val_avg['border_key_rate']:.3f} "
                f"val_mpjpe={val_avg['mpjpe']:.2f} epoch_s={epoch_seconds:.1f}"
            )

            score = float(val_avg[ckpt_metric])
            improved = score > best_val_score if higher_is_better else score < best_val_score
            if improved:
                best_val_score = score
            best_val_mpjpe = min(best_val_mpjpe, val_avg["mpjpe"])

            state = {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "best_val_mpjpe": best_val_mpjpe,
                "best_val_score": best_val_score,
                "checkpoint_metric": ckpt_metric,
                "config": vars(args),
                "circular_angles": circular_angles,
                "num_joints": num_joints,
            }
            torch.save(state, ckpt_dir / "last.pt")
            if improved:
                torch.save(state, ckpt_dir / "best.pt")

    print(f"Training completed. Artifacts saved to: {run_dir}")


if __name__ == "__main__":
    main()
