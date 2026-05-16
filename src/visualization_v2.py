from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Patch

if "--interactive" not in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from data_utils import load_split_npz, _resample_to_length
from dataview import Human36mDataView
from model import STGT


def _detect_pose_representation(data_root: Path, split: str) -> str:
    split_path = data_root / f"{split}.npz"
    data = np.load(split_path, allow_pickle=True)
    if "pose_representation" in data.files:
        rep_arr = data["pose_representation"]
        if rep_arr.size > 0:
            return str(rep_arr.reshape(-1)[0])
    return "xyz"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Render per-frame 3d overlays for original vs reconstructed motion (default oblique frontal view)."
    )
    p.add_argument("--data-root", type=str, default="runs/human36m_parsed")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    p.add_argument("--index", type=int, default=0, help="Sample index in split.")
    p.add_argument("--seq-len", type=int, default=96)
    p.add_argument(
        "--output-dir",
        type=str,
        default="runs/visualization_v2",
        help="Directory to save per-frame PNG files.",
    )
    p.add_argument(
        "--max-frames",
        type=int,
        default=-1,
        help="Optional cap for number of frames to render (-1 means all).",
    )
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument(
        "--pose-representation",
        type=str,
        default="auto",
        choices=["auto", "xyz", "raw_angles"],
        help="Must match training. 'auto' reads npz tag or defaults to xyz.",
    )
    p.add_argument(
        "--spatial-align",
        type=str,
        default="snap_recon_root",
        choices=["none", "snap_recon_root", "both_root_relative"],
        help=(
            "Per-frame alignment before drawing. "
            "snap_recon_root: translate reconstruction so joint 0 (pelvis) matches GT. "
            "both_root_relative: subtract each skeleton's root (articulation-only view)."
        ),
    )
    p.add_argument(
        "--view-elev",
        type=float,
        default=22.0,
        help="Matplotlib mplot3d elevation (degrees). Default ~above horizon to avoid a feet-up shot.",
    )
    p.add_argument(
        "--view-azim",
        type=float,
        default=-120.0,
        help="Matplotlib mplot3d azimuth (degrees). Default ~45° from cardinal for oblique frontal view.",
    )
    p.add_argument(
        "--interactive",
        action="store_true",
        help="Play 3D overlay in an interactive matplotlib window; skip PNG export and temporal_diagnostics.png.",
    )
    p.add_argument("--fps", type=float, default=24.0, help="Playback FPS when --interactive.")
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


def set_axes_equal_3d(ax: plt.Axes) -> None:
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()
    x_range = abs(x_limits[1] - x_limits[0])
    y_range = abs(y_limits[1] - y_limits[0])
    z_range = abs(z_limits[1] - z_limits[0])
    radius = 0.5 * max(x_range, y_range, z_range)
    x_mid = np.mean(x_limits)
    y_mid = np.mean(y_limits)
    z_mid = np.mean(z_limits)
    ax.set_xlim3d([x_mid - radius, x_mid + radius])
    ax.set_ylim3d([y_mid - radius, y_mid + radius])
    ax.set_zlim3d([z_mid - radius, z_mid + radius])


def save_temporal_diagnostics_png(
    inflection_score: np.ndarray,
    beta: np.ndarray,
    rho: np.ndarray,
    key_indices: np.ndarray,
    key_durations: np.ndarray,
    key_confidence: np.ndarray,
    output_path: Path,
) -> None:
    """Plot Inflection locator, softmax mass split (rho vs kinematic slots), and u(t,k).

    Interpretation hygiene (aligned with ``STGT`` forward):
    * Every timestep runs *both* a posture latent stream (gated cumulatively by ``rho``) and a
      kinematic stream (pulse mixture ``psi * u``, cum-sum in latent time). Outputs add at joints.
      ``rho[t]`` and ``u[t,:]`` are one softmax over `{background rho, K key slots}`, so
      ``sum_k u[t,k] = 1 - rho[t]``.
    * Key slot centers vertical lines locate *which Gaussian kernel* attaches where; orange spans
      only sketch causal forward support (~2*dur after onset), **not** an exclusive kinematic ROI.
      """
    t_max = inflection_score.shape[0]
    frames = np.arange(t_max, dtype=np.float64)
    rho = np.asarray(rho, dtype=np.float64).reshape(-1)
    if rho.shape[0] != t_max:
        raise ValueError(f"rho length {rho.shape[0]} != inflection horizon {t_max}")
    beta = np.asarray(beta, dtype=np.float64)
    kin_mass_direct = beta.sum(axis=1)

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(12, 11),
        sharex=True,
        gridspec_kw={"height_ratios": [1.0, 1.05, 1.3]},
    )
    ax_inf, ax_mass, beta_ax = axes

    ax_inf.plot(frames, inflection_score, color="purple", linewidth=2.0, label="inflection_score")
    ax_inf.set_xlim(0.0, max(1.0, float(t_max - 1)))
    ax_inf.set_ylim(0.0, max(1.0, float(np.max(inflection_score)) + 0.05))
    ax_inf.set_ylabel("InflectionNet")
    ax_inf.set_title("Locator score (kinematic key *selection*, not lone temporal support)")
    ax_inf.grid(True, alpha=0.25)

    used_span_patch = False
    for slot_m, (idx, dur, conf) in enumerate(
        zip(key_indices, key_durations, key_confidence),
    ):
        idx_int = int(idx)
        if idx_int < 0 or idx_int >= t_max:
            continue
        # Forward causal kernel: illustrative band [center, center + ~2*dur], same as Gaussian width.
        left = float(idx_int)
        span = max(1.0, 2.0 * float(dur))
        right = min(float(t_max - 1), left + span)
        ax_inf.axvspan(left, right, color="orange", alpha=0.085, linewidth=0, zorder=0)
        used_span_patch = True
        ax_inf.axvline(left, color="red", linestyle="--", alpha=0.72, linewidth=1.1)
        ax_inf.scatter(
            [left],
            [float(inflection_score[idx_int])],
            s=(40.0 + 140.0 * float(conf)),
            color="red",
            alpha=0.88,
            zorder=4,
            label="key slot centers" if slot_m == 0 else "",
        )
        txt_y = float(np.minimum(0.98, float(inflection_score[idx_int]) + 0.06))
        ax_inf.text(
            left,
            txt_y,
            f"k{slot_m}\nc={conf:.2f}\nd={dur:.2f}",
            color="darkred",
            fontsize=8,
            ha="center",
            va="bottom",
        )

    ax_inf.axhline(0.0, color="0.85", linewidth=0.8, linestyle=":")
    handles, labels_ax = ax_inf.get_legend_handles_labels()
    if used_span_patch:
        handles.append(Patch(facecolor=(1.0, 0.54, 0.0), alpha=0.11, edgecolor="none"))
        labels_ax.append("illustrative forward kernel extent (~2*dur)")
    ax_inf.legend(handles, labels_ax, loc="upper right", fontsize=9)

    # --- Mass split: softmax slice vs sum of kinematic slots (sanity overlap) ---
    ax_mass.plot(frames, rho, color="forestgreen", linewidth=2.0, label="rho (background / posture softmax mass)")
    ax_mass.plot(
        frames,
        kin_mass_direct,
        color="tomato",
        linewidth=2.2,
        linestyle="--",
        alpha=0.95,
        label="sum_k u[t,k]  (= 1 − rho)",
    )
    ax_mass.set_ylim(0.0, 1.02)
    ax_mass.set_ylabel("Softmax mass")
    ax_mass.set_title("Each frame allocates mass between ρ (posture-accum gate) vs key slots Σu (kin pulses)")
    ax_mass.grid(True, alpha=0.25)
    ax_mass.legend(loc="upper right", fontsize=9)

    beta_img = beta_ax.imshow(
        beta.T,
        aspect="auto",
        origin="lower",
        interpolation="nearest",
        cmap="magma",
        extent=[0.0, max(1.0, float(beta.shape[0] - 1)), -0.5, beta.shape[1] - 0.5],
    )
    frame_last = float(max(1.0, beta.shape[0] - 1))
    for slot_m, idx in enumerate(key_indices.reshape(-1).astype(np.int64)):
        if idx < 0 or idx >= t_max:
            continue
        xpos = float(np.clip(idx, 0.0, frame_last))
        beta_ax.axvline(xpos, color="cyan", linestyle="--", alpha=0.55, linewidth=1.0)
        beta_ax.text(
            xpos,
            slot_m,
            f"m{slot_m}",
            color="white",
            fontsize=8,
            ha="center",
            va="center",
        )

    beta_ax.set_title(
        "Kinematic softmax slice u(t, m): which key-slot pulse gets weight given (1 − rho) kinematic fraction"
    )
    beta_ax.set_ylabel("Key slot index m (column of u)")
    beta_ax.set_xlabel("Frame t")
    fig.colorbar(beta_img, ax=beta_ax, fraction=0.025, pad=0.02, label="u[t, m]")
    fig.suptitle(
        (
            r"Causal build: posture $b_{\mathrm{lat}}(t)=\mathrm{cum}_\tau(\rho_\tau\cdot\Delta posture)$; "
            r"kinematic lat.\ $=\mathrm{cum}_\tau(\psi u)$; reconstruction $\hat{X}_t=\hat{p}_t+\hat{k}_t$ every frame"
        ),
        fontsize=10,
    )
    fig.tight_layout(rect=[0.0, 0.03, 1.0, 0.93])
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def load_model_from_checkpoint(
    ckpt_path: Path, num_joints: int, seq_len: int, device: torch.device
) -> STGT:
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt.get("config", {})
    num_classes = int(ckpt["model"]["classifier.bias"].shape[0])
    model = STGT(
        num_joints=num_joints,
        num_frames=seq_len,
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
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()
    return model


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    interactive = bool(args.interactive)
    output_dir = Path(args.output_dir).expanduser().resolve()
    if not interactive:
        output_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_root).expanduser().resolve()

    viewer = Human36mDataView()
    rep = (
        _detect_pose_representation(data_root, args.split)
        if args.pose_representation == "auto"
        else args.pose_representation
    )
    poses, labels = load_split_npz(data_root, args.split)
    if len(labels) == 0:
        raise RuntimeError(f"Split '{args.split}' is empty.")
    idx = max(0, min(int(args.index), len(labels) - 1))
    seq_raw = np.asarray(poses[idx], dtype=np.float32)
    seq_raw = _resample_to_length(seq_raw, int(args.seq_len))
    pose_mean = seq_raw.mean(axis=(0, 1), keepdims=True)
    pose_std = seq_raw.std(axis=(0, 1), keepdims=True) + 1e-6
    seq_norm = (seq_raw - pose_mean) / pose_std
    x = torch.from_numpy(seq_norm).unsqueeze(0).to(device)

    ckpt_path = Path(args.checkpoint).expanduser().resolve()
    model = load_model_from_checkpoint(
        ckpt_path=ckpt_path, num_joints=int(seq_norm.shape[1]), seq_len=args.seq_len, device=device
    )

    with torch.no_grad():
        _, _, recon = model(x, return_aux=True, return_reconstruction=True)

    original_n = recon["x_input"][0].detach().cpu().numpy()
    reconstructed_n = recon["x_recon"][0].detach().cpu().numpy()
    original = original_n * pose_std + pose_mean
    reconstructed = reconstructed_n * pose_std + pose_mean
    if rep == "raw_angles":
        original = viewer.angles_sequence_to_xyz(original)
        reconstructed = viewer.angles_sequence_to_xyz(reconstructed)
    print(
        f"pose_representation={rep} sample_index={idx} split={args.split} "
        f"spatial_align={args.spatial_align}"
    )

    inflection_score = recon["inflection_score"][0].detach().cpu().numpy()  # [T]
    beta = recon["beta"][0].detach().cpu().numpy()  # [T, K]
    key_indices = recon["key_indices"][0].detach().cpu().numpy().astype(np.int32)  # [K]
    key_durations = recon["key_durations"][0].detach().cpu().numpy()  # [K]
    key_confidence = recon["key_confidence"][0].detach().cpu().numpy()  # [K]
    t_total = original.shape[0]
    t_render = t_total if args.max_frames < 0 else min(t_total, args.max_frames)

    orig_vis = np.empty((t_render, original.shape[1], original.shape[2]), dtype=np.float32)
    reco_vis = np.empty_like(orig_vis)
    for t in range(t_render):
        g = original[t]
        r = reconstructed[t]
        if args.spatial_align == "none":
            gt_d, rec_d = np.asarray(g, np.float32).copy(), np.asarray(r, np.float32).copy()
        elif args.spatial_align == "snap_recon_root":
            gt_d, rec_d = _snap_recon_root_to_gt(g, r, root_index=0)
        elif args.spatial_align == "both_root_relative":
            gt_d, rec_d = _subtract_root(g, 0), _subtract_root(r, 0)
        else:
            raise ValueError(args.spatial_align)
        orig_vis[t] = gt_d
        reco_vis[t] = rec_d

    # Global bounds for consistent camera framing across all frames (after alignment).
    stack = np.concatenate([orig_vis, reco_vis], axis=0)
    mins = stack.min(axis=(0, 1))
    maxs = stack.max(axis=(0, 1))
    center = 0.5 * (mins + maxs)
    radius = 0.6 * float(np.max(maxs - mins) + 1e-6)

    _align_note = {
        "none": "",
        "snap_recon_root": " · pelvis-aligned",
        "both_root_relative": " · root-relative",
    }[args.spatial_align]

    def _draw_overlay_frame(ti: int):
        fig = plt.figure(figsize=(6, 6))
        ax = fig.add_subplot(111, projection="3d")
        viewer.draw_frame_on_axis(
            ax=ax,
            frame=orig_vis[ti],
            line_color="red",
            joint_color="red",
            alpha=0.95,
            linewidth=2.4,
            linestyle="-",
        )
        viewer.draw_frame_on_axis(
            ax=ax,
            frame=reco_vis[ti],
            line_color="blue",
            joint_color="blue",
            alpha=0.55,
            linewidth=2.0,
            linestyle="--",
        )
        ax.set_title(f"Frame {ti}{_align_note}")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.set_proj_type("ortho")
        ax.view_init(elev=float(args.view_elev), azim=float(args.view_azim))
        ax.set_xlim3d([center[0] - radius, center[0] + radius])
        ax.set_ylim3d([center[1] - radius, center[1] + radius])
        ax.set_zlim3d([center[2] - radius, center[2] + radius])
        set_axes_equal_3d(ax)
        ax.grid(True, alpha=0.25)
        return fig, ax

    if interactive:
        fig = plt.figure(figsize=(6, 6))
        ax = fig.add_subplot(111, projection="3d")
        fps = float(args.fps) if float(args.fps) > 1e-6 else 24.0
        interval_ms = max(5.0, 1000.0 / fps)

        def tick(ti: int) -> None:
            ax.clear()
            viewer.draw_frame_on_axis(
                ax=ax,
                frame=orig_vis[ti],
                line_color="red",
                joint_color="red",
                alpha=0.95,
                linewidth=2.4,
                linestyle="-",
            )
            viewer.draw_frame_on_axis(
                ax=ax,
                frame=reco_vis[ti],
                line_color="blue",
                joint_color="blue",
                alpha=0.55,
                linewidth=2.0,
                linestyle="--",
            )
            ax.set_title(f"Frame {ti}{_align_note}")
            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            ax.set_zlabel("Z")
            ax.set_proj_type("ortho")
            ax.view_init(elev=float(args.view_elev), azim=float(args.view_azim))
            ax.set_xlim3d([center[0] - radius, center[0] + radius])
            ax.set_ylim3d([center[1] - radius, center[1] + radius])
            ax.set_zlim3d([center[2] - radius, center[2] + radius])
            set_axes_equal_3d(ax)
            ax.grid(True, alpha=0.25)

        _ = FuncAnimation(fig, tick, frames=t_render, interval=interval_ms, repeat=True, blit=False)
        plt.show(block=True)
        print(
            "Interactive window closed. (No PNG saved; omit --interactive to export frames + "
            "temporal_diagnostics.png.)"
        )
        return

    for t in range(t_render):
        fig, ax = _draw_overlay_frame(t)
        out_path = output_dir / f"{t:04d}.png"
        fig.tight_layout()
        fig.savefig(out_path, dpi=160)
        plt.close(fig)

    rho_series = recon["rho"][0].detach().cpu().numpy()
    diagnostics_path = output_dir / "temporal_diagnostics.png"
    save_temporal_diagnostics_png(
        inflection_score=inflection_score[:t_render],
        beta=beta[:t_render, :],
        rho=rho_series[:t_render],
        key_indices=key_indices,
        key_durations=key_durations,
        key_confidence=key_confidence,
        output_path=diagnostics_path,
    )

    print(
        f"Saved {t_render} frame visualizations to {output_dir} "
        f"and temporal diagnostics to {diagnostics_path} "
        f"(sample_index={args.index}, split={args.split}, checkpoint={ckpt_path})"
    )


if __name__ == "__main__":
    main()
