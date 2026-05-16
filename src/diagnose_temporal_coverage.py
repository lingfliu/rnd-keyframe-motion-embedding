"""
Export per-frame diagnostics to analyze ρ vs kinematic mass vs motion intensity vs reconstruction error.

Typical workflow (matches visualization_v2 data path + normalization):

  PYTHONPATH=src python src/diagnose_temporal_coverage.py \\
    --checkpoint runs/my_experiment_2/checkpoints/best.pt \\
    --data-root runs/human36m_parsed --split val --index 7 \\
    --output-dir runs/viz_fixed_full_aligned/diag

Outputs:
  - temporal_coverage_digest.png — aligned curves + optional illustrative kernel-cover count
  - temporal_coverage_arrays.npz  — raw arrays for custom plots / correlation
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from data_utils import MotionSplitDataset, load_split_npz, _resample_to_length
from dataview import Human36mDataView
from model import STGT, STGT2


def _detect_pose_representation(data_root: Path, split: str) -> str:
    split_path = data_root / f"{split}.npz"
    data = np.load(split_path, allow_pickle=True)
    if "pose_representation" in data.files:
        rep_arr = data["pose_representation"]
        if rep_arr.size > 0:
            return str(rep_arr.reshape(-1)[0])
    return "xyz"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ρ / u / motion / per-frame error diagnostics for STGT & STGT2.")
    p.add_argument("--data-root", type=str, default="runs/human36m_parsed")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--seq-len", type=int, default=96)
    p.add_argument("--output-dir", type=str, default="runs/temporal_coverage_diag")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument(
        "--pose-representation",
        type=str,
        default="auto",
        choices=["auto", "xyz", "raw_angles"],
    )
    p.add_argument(
        "--spatial-align",
        type=str,
        default="snap_recon_root",
        choices=["none", "snap_recon_root", "both_root_relative"],
        help="Same as visualization_v2: how to align GT vs recon before per-frame MPJPE.",
    )
    p.add_argument(
        "--motion-threshold-quantile",
        type=float,
        default=0.75,
        help="Frames with normalized motion above this quantile are 'high-motion' for gap stats.",
    )
    p.add_argument(
        "--kin-low-threshold",
        type=float,
        default=0.25,
        help="Frames with sum_k u(t,k) = 1-rho below this count as 'low kinematic mass'.",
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


def _snap_recon_root_to_gt(
    gt_frame: np.ndarray, recon_frame: np.ndarray, root_index: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    gt = np.array(gt_frame, dtype=np.float32, copy=True)
    rec = np.array(recon_frame, dtype=np.float32, copy=True)
    rec += gt[root_index] - rec[root_index]
    return gt, rec


def _subtract_root(frame: np.ndarray, root_index: int = 0) -> np.ndarray:
    fr = np.array(frame, dtype=np.float32, copy=True)
    fr -= fr[root_index:root_index + 1]
    return fr


def build_model_from_checkpoint_dict(
    ckpt: dict, num_joints: int, seq_len: int, device: torch.device
) -> torch.nn.Module:
    cfg = ckpt.get("config", {})
    arch = str(cfg.get("arch", "stgt"))
    num_classes = int(ckpt["model"]["classifier.bias"].shape[0])
    common = dict(
        num_joints=num_joints,
        num_frames=seq_len,
        num_classes=num_classes,
        hidden_dim=int(cfg.get("hidden_dim", 576)),
        num_transformer_layers=int(cfg.get("layers", 3)),
        num_heads=int(cfg.get("num_heads", 4)),
        dropout=float(cfg.get("dropout", 0.1)),
        dt=float(cfg.get("dt", 1.0)),
        min_center_distance=float(cfg.get("min_center_distance", 4.0)),
        min_assignment_mass=float(cfg.get("min_assignment_mass", 0.02)),
        dyn_acc_weight=float(cfg.get("dyn_acc_weight", 0.5)),
    )
    if arch == "stgt2":
        model = STGT2(
            **common,
            spatial_transformer_layers=int(cfg.get("spatial_layers", 2)),
            max_keyframes=int(cfg.get("num_keyframes", 8)),
        ).to(device)
    else:
        model = STGT(
            **common,
            num_keyframes=int(cfg.get("num_keyframes", 8)),
        ).to(device)
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()
    return model


def _per_frame_motion(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """x [T,J,C]. Returns motion_at_frame [T] (0 at t=0), disp edge [T-1] aligned to frames 1..T-1."""
    t = x.shape[0]
    if t < 2:
        return np.zeros((t,), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    d = np.linalg.norm((x[1:] - x[:-1]).reshape(t - 1, -1), axis=-1)
    motion_at = np.concatenate([[0.0], d.astype(np.float64)])
    return motion_at, d.astype(np.float64)


def _per_frame_mpjpe_xyz(
    original: np.ndarray,
    reconstructed: np.ndarray,
    spatial_align: str,
) -> np.ndarray:
    """Root-relative joint L2 mean per frame."""
    out = np.empty(original.shape[0], dtype=np.float64)
    for t in range(original.shape[0]):
        g = original[t]
        r = reconstructed[t]
        if spatial_align == "none":
            gt_d, rec_d = np.asarray(g, np.float32), np.asarray(r, np.float32)
        elif spatial_align == "snap_recon_root":
            gt_d, rec_d = _snap_recon_root_to_gt(g, r, root_index=0)
        elif spatial_align == "both_root_relative":
            gt_d, rec_d = _subtract_root(g, 0), _subtract_root(r, 0)
        else:
            raise ValueError(spatial_align)
        out[t] = float(np.linalg.norm(gt_d - rec_d, axis=-1).mean())
    return out


def illustrative_kernel_cover_count(
    t_max: int, key_indices: np.ndarray, key_durations: np.ndarray
) -> np.ndarray:
    """How many keys' ~2*dur forward bands cover each frame (same heuristic as temporal_diagnostics)."""
    cov = np.zeros(t_max, dtype=np.int32)
    for idx, dur in zip(np.asarray(key_indices).reshape(-1), np.asarray(key_durations).reshape(-1)):
        c = int(idx)
        if c < 0 or c >= t_max:
            continue
        span = max(1.0, 2.0 * float(dur))
        right_lim = min(float(t_max - 1), float(c) + span)
        for t_int in range(t_max):
            if float(c) <= float(t_int) <= right_lim:
                cov[t_int] += 1
    return cov


def save_digest_png(
    frames: np.ndarray,
    motion_w: np.ndarray,
    rho: np.ndarray,
    kin_mass: np.ndarray,
    max_u: np.ndarray,
    mpjpe_pf: np.ndarray,
    kern_cover_count: np.ndarray,
    gap_mask: np.ndarray,
    rho_motion_product: np.ndarray,
    meta: dict,
    output_path: Path,
) -> None:
    t_max = rho.shape[0]
    fig, axes = plt.subplots(7, 1, figsize=(13, 16), sharex=True, gridspec_kw={"hspace": 0.22})
    fig.suptitle(
        f"split={meta.get('split')} index={meta.get('index')} arch={meta.get('arch')} align={meta.get('spatial_align')}",
        fontsize=11,
    )

    axes[0].fill_between(frames, 0.0, motion_w, alpha=0.35, color="slategray", step="mid")
    axes[0].set_ylabel("Motion w")
    axes[0].set_title(
        r"Normalized $||\Delta x||$ per clip (÷ temporal mean); t$\geq$1 from edge $x_t-x_{t-1}$"
    )
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(frames, rho, color="forestgreen", lw=2.0)
    axes[1].set_ylim(0, 1.02)
    axes[1].set_ylabel(r"$\rho_t$")
    axes[1].set_title("Posture softmax mass")
    axes[1].grid(True, alpha=0.25)

    axes[2].plot(frames, kin_mass, color="tomato", lw=2.0, label=r"$1-\rho=\sum_k u$")
    axes[2].plot(frames, max_u, color="purple", lw=1.4, alpha=0.85, label=r"$\max_k u_{t,k}$")
    axes[2].set_ylim(0, 1.02)
    axes[2].set_ylabel("Kin mass")
    axes[2].legend(loc="upper right", fontsize=8)
    axes[2].grid(True, alpha=0.25)

    axes[3].plot(frames, mpjpe_pf, color="brown", lw=1.8)
    axes[3].set_ylabel("PF-MPJPE")
    axes[3].set_title("Per-frame mean joint L2 (after spatial align)")
    axes[3].grid(True, alpha=0.25)

    axes[4].step(frames, kern_cover_count, where="mid", color="darkorange")
    axes[4].set_ylabel("# keys")
    axes[4].set_title("Illustrative kernel cover count (~2×dur bands, causal forward)")
    axes[4].grid(True, alpha=0.25)

    axes[5].plot(frames, rho_motion_product, color="teal", lw=1.6)
    axes[5].set_ylabel(r"$w\cdot\rho$")
    axes[5].set_title("Motion-weighted posture (training-style proxy for kinematic pressure)")
    axes[5].grid(True, alpha=0.25)

    gap_vis = gap_mask.astype(np.float64)
    axes[6].fill_between(frames, 0.0, gap_vis, step="mid", alpha=0.45, color="crimson")
    axes[6].set_ylim(-0.1, 1.1)
    axes[6].set_ylabel("gap")
    axes[6].set_xlabel("Frame t")
    axes[6].set_title(meta["gap_title"])
    axes[6].grid(True, alpha=0.25)

    fig.savefig(output_path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    data_root = Path(args.data_root).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(args.checkpoint).expanduser().resolve()

    rep = (
        _detect_pose_representation(data_root, args.split)
        if args.pose_representation == "auto"
        else args.pose_representation
    )

    poses, labels = load_split_npz(str(data_root), args.split)
    if len(labels) == 0:
        raise RuntimeError(f"Split '{args.split}' is empty.")

    viewer = Human36mDataView()
    idx = max(0, min(int(args.index), len(labels) - 1))
    seq_raw = np.asarray(poses[idx], dtype=np.float32)
    seq_raw = _resample_to_length(seq_raw, int(args.seq_len))
    pose_mean = seq_raw.mean(axis=(0, 1), keepdims=True)
    pose_std = seq_raw.std(axis=(0, 1), keepdims=True) + 1e-6
    seq_norm = (seq_raw - pose_mean) / pose_std

    ds = MotionSplitDataset(poses, labels, seq_len=args.seq_len)
    x_tensor, _ = ds[idx]
    x_tensor = x_tensor.unsqueeze(0).to(device)

    ckpt = torch.load(ckpt_path, map_location=device)
    cfg_arch = str(ckpt.get("config", {}).get("arch", "stgt"))

    model = build_model_from_checkpoint_dict(
        ckpt, num_joints=int(seq_norm.shape[1]), seq_len=int(args.seq_len), device=device
    )

    with torch.no_grad():
        _, _, recon = model(x_tensor, return_aux=True, return_reconstruction=True)

    x_in = recon["x_input"][0].detach().cpu().numpy()
    x_rec = recon["x_recon"][0].detach().cpu().numpy()
    original_n = x_in
    reconstructed_n = x_rec
    original = original_n * pose_std + pose_mean
    reconstructed = reconstructed_n * pose_std + pose_mean
    if rep == "raw_angles":
        original = viewer.angles_sequence_to_xyz(original)
        reconstructed = viewer.angles_sequence_to_xyz(reconstructed)

    rho = recon["rho"][0].detach().cpu().numpy().astype(np.float64)
    u = recon["beta"][0].detach().cpu().numpy().astype(np.float64)
    kin_mass = u.sum(axis=-1)
    max_u = u.max(axis=-1)
    key_indices = recon["key_indices"][0].detach().cpu().numpy()
    key_durations = recon["key_durations"][0].detach().cpu().numpy()

    t_max = rho.shape[0]
    frames = np.arange(t_max, dtype=np.float64)

    motion_at, disp_edge = _per_frame_motion(x_in)
    w = np.ones_like(motion_at, dtype=np.float64)
    if disp_edge.size > 0:
        mu = float(np.mean(disp_edge) + 1e-8)
        w[1:] = disp_edge / mu
    rho_motion_product = w * rho

    mpjpe_pf = _per_frame_mpjpe_xyz(original, reconstructed, args.spatial_align)
    kern_cov = illustrative_kernel_cover_count(t_max, key_indices, key_durations)

    m_pos = motion_at[motion_at > 0]
    if m_pos.size > 0:
        m_thr = float(np.quantile(m_pos, args.motion_threshold_quantile))
    else:
        m_thr = 0.0
    high_m = motion_at >= m_thr
    low_kin = kin_mass < args.kin_low_threshold
    gap_mask = high_m & low_kin
    gap_mask[0] = False

    summary = {
        "split": args.split,
        "index": idx,
        "arch": cfg_arch,
        "pose_representation": rep,
        "spatial_align": args.spatial_align,
        "mean_mpjpe_per_frame": float(mpjpe_pf.mean()),
        "mean_rho": float(rho.mean()),
        "mean_kin_mass": float(kin_mass.mean()),
        "fraction_frames_gap_heuristic": float(gap_mask.mean()),
        "mean_mpjpe_on_gap_frames": float(mpjpe_pf[gap_mask].mean()) if gap_mask.any() else None,
        "mean_mpjpe_off_gap_frames": float(mpjpe_pf[~gap_mask].mean()),
        "motion_threshold_quantile": args.motion_threshold_quantile,
        "kin_low_threshold": args.kin_low_threshold,
        "checkpoint": str(ckpt_path),
        "gap_title": (
            f"Gap: motion >= q{args.motion_threshold_quantile} & kin_mass < {args.kin_low_threshold} "
            f"(heuristic for 'high motion but low Σu')"
        ),
    }

    npz_path = out_dir / "temporal_coverage_arrays.npz"
    np.savez(
        npz_path,
        frames=frames,
        rho=rho,
        u=u,
        kin_mass=kin_mass,
        max_u=max_u,
        motion_at_frame=motion_at,
        motion_weight=w,
        disp_edge=disp_edge,
        rho_motion_product=rho_motion_product,
        per_frame_mpjpe=mpjpe_pf,
        illustrative_kernel_cover_count=kern_cov,
        gap_mask_heuristic=gap_mask.astype(np.int8),
        key_indices=key_indices,
        key_durations=key_durations,
        key_confidence=recon["key_confidence"][0].detach().cpu().numpy(),
    )

    png_path = out_dir / "temporal_coverage_digest.png"
    save_digest_png(
        frames=frames,
        motion_w=w,
        rho=rho,
        kin_mass=kin_mass,
        max_u=max_u,
        mpjpe_pf=mpjpe_pf,
        kern_cover_count=kern_cov,
        gap_mask=gap_mask,
        rho_motion_product=rho_motion_product,
        meta=dict(summary),
        output_path=png_path,
    )

    json_path = out_dir / "temporal_coverage_summary.json"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(f"Wrote {npz_path}")
    print(f"Wrote {png_path}")
    print(f"Wrote {json_path}")


if __name__ == "__main__":
    main()
