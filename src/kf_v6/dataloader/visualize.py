"""Diagnostic figures for parsed Human3.6M splits.

Each selected sequence gets a folder with:

- ``raw_as_xyz_vs_fk.png`` — stored numbers as Cartesian vs canonical H36M FK
- ``approx_vs_canonical_fk.png`` — previous invented 17-joint FK vs H36M FK
- ``fk_multiview.png`` — FK front / side / top at several times
- ``fk_axis_convention.png`` — as-is (Z up) vs Y-up remap
- ``angle_traces.png`` — selected joint channels over time
- ``bone_length.png`` — three bones, raw-as-xyz vs FK
- ``floor_trajectory.png`` — joint-0 XY path

Plus split-level ``pelvis_height.png`` and ``joint_histograms.png``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from dataview.human36m_view import Human36mDataView
from kf_v6.dataloader.inspect import _bone_lengths, _fk_xyz
from kf_v6.dataloader.load import ParsedSplit, load_parsed_split
from kf_v6.geometry import H36M17_JOINT_NAMES
from kinematics.h36m_fk import approx_fk17_torch

_VIEW = Human36mDataView()

# Default val indices: standing, sitting, sitting-down, walking-dog, walking.
DEFAULT_VAL_INDICES: tuple[int, ...] = (0, 16, 18, 24, 28)
DEFAULT_VAL_INDICES_XYZ: tuple[int, ...] = (0, 15, 16, 27, 28)

TRACE_JOINTS: tuple[int, ...] = (1, 2, 5, 10, 11, 15)


def _even_indices(t: int, n: int) -> np.ndarray:
    if t <= n:
        return np.arange(t, dtype=np.int64)
    return np.linspace(0, t - 1, num=n).astype(np.int64)


def _set_axes_equal(ax: plt.Axes) -> None:
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()
    radius = 0.5 * max(
        abs(x_limits[1] - x_limits[0]),
        abs(y_limits[1] - y_limits[0]),
        abs(z_limits[1] - z_limits[0]),
    )
    x_mid = float(np.mean(x_limits))
    y_mid = float(np.mean(y_limits))
    z_mid = float(np.mean(z_limits))
    ax.set_xlim3d([x_mid - radius, x_mid + radius])
    ax.set_ylim3d([y_mid - radius, y_mid + radius])
    ax.set_zlim3d([z_mid - radius, z_mid + radius])


def _draw_frame(
    ax: plt.Axes,
    frame: np.ndarray,
    *,
    elev: float,
    azim: float,
    title: str,
    line_color: str = "0.15",
    joint_color: str = "C3",
) -> None:
    _VIEW.draw_frame_on_axis(
        ax, frame, line_color=line_color, joint_color=joint_color, linewidth=1.8
    )
    ax.view_init(elev=elev, azim=azim)
    ax.set_proj_type("ortho")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.grid(True, alpha=0.25)
    _set_axes_equal(ax)
    ax.tick_params(labelsize=7)


def _remap_y_up(xyz: np.ndarray) -> np.ndarray:
    """Human3.6M camera convention: stored Y is up → plot (x, z, y)."""
    return xyz[..., [0, 2, 1]]


def _center_frame_xy(frame: np.ndarray) -> np.ndarray:
    """Subtract this frame's root XY so the subplot shows articulation, not walking."""
    out = np.asarray(frame, dtype=np.float32).copy()
    out[:, 0] = out[:, 0] - out[0, 0]
    out[:, 1] = out[:, 1] - out[0, 1]
    return out


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


def _fig_raw_vs_fk(
    raw_frame: np.ndarray,
    fk_frame: np.ndarray,
    dest: Path,
    *,
    frame_label: str,
) -> Path:
    views = (
        (18.0, -90.0, "front"),
        (18.0, 0.0, "side"),
        (90.0, -90.0, "top"),
    )
    fig = plt.figure(figsize=(11.5, 7.2))
    for col, (elev, azim, name) in enumerate(views):
        ax = fig.add_subplot(2, 3, col + 1, projection="3d")
        _draw_frame(ax, raw_frame, elev=elev, azim=azim, title=f"raw as xyz · {name}")
        ax = fig.add_subplot(2, 3, col + 4, projection="3d")
        _draw_frame(
            ax,
            fk_frame,
            elev=elev,
            azim=azim,
            title=f"H36M FK · {name}",
            line_color="0.20",
            joint_color="C0",
        )
    fig.suptitle(
        f"{frame_label}: stored numbers plotted as Cartesian (top) vs canonical H36M FK (bottom). "
        "A rigid standing body on top would mean the dump is already xyz.",
        fontsize=10,
    )
    return _save(fig, dest)


def _fig_approx_vs_canonical(
    approx_frame: np.ndarray,
    canonical_frame: np.ndarray,
    dest: Path,
    *,
    frame_label: str,
) -> Path:
    views = (
        (18.0, -90.0, "front"),
        (18.0, 0.0, "side"),
        (90.0, -90.0, "top"),
    )
    fig = plt.figure(figsize=(11.5, 7.2))
    for col, (elev, azim, name) in enumerate(views):
        ax = fig.add_subplot(2, 3, col + 1, projection="3d")
        _draw_frame(
            ax,
            approx_frame,
            elev=elev,
            azim=azim,
            title=f"invented 17-joint FK · {name}",
            line_color="0.35",
            joint_color="C3",
        )
        ax = fig.add_subplot(2, 3, col + 4, projection="3d")
        _draw_frame(
            ax,
            canonical_frame,
            elev=elev,
            azim=azim,
            title=f"H36M 32-tree FK · {name}",
            line_color="0.20",
            joint_color="C0",
        )
    fig.suptitle(
        f"{frame_label}: previous invented bones (top) vs Martinez/Jain H36M offsets (bottom).",
        fontsize=10,
    )
    return _save(fig, dest)


def _fig_fk_multiview(
    fk: np.ndarray,
    times: np.ndarray,
    orig_times: list[int],
    dest: Path,
    title: str,
) -> Path:
    n = len(times)
    frames = [_center_frame_xy(fk[int(ti)]) for ti in times]
    stacked = np.stack(frames, axis=0)
    lo = stacked.reshape(-1, 3).min(axis=0)
    hi = stacked.reshape(-1, 3).max(axis=0)
    mid = 0.5 * (lo + hi)
    radius = 0.5 * float(np.max(hi - lo)) + 1e-3

    fig = plt.figure(figsize=(2.6 * n, 7.6))
    views = ((18.0, -90.0, "front"), (18.0, 0.0, "side"), (90.0, -90.0, "top"))
    for row, (elev, azim, vname) in enumerate(views):
        for col, frame in enumerate(frames):
            ax = fig.add_subplot(3, n, row * n + col + 1, projection="3d")
            frame_id = orig_times[col] if col < len(orig_times) else int(times[col])
            _draw_frame(
                ax,
                frame,
                elev=elev,
                azim=azim,
                title=f"t={frame_id} {vname}" if row == 0 else vname,
                line_color="0.20",
                joint_color="C0",
            )
            ax.set_xlim3d([mid[0] - radius, mid[0] + radius])
            ax.set_ylim3d([mid[1] - radius, mid[1] + radius])
            ax.set_zlim3d([mid[2] - radius, mid[2] + radius])
    fig.suptitle(title, fontsize=10)
    return _save(fig, dest)


def _fig_axis_convention(fk: np.ndarray, frame_i: int, dest: Path) -> Path:
    frame = fk[frame_i]
    yup = _remap_y_up(frame[None])[0]
    fig = plt.figure(figsize=(9.5, 4.6))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    _draw_frame(
        ax,
        frame,
        elev=18.0,
        azim=-90.0,
        title="as-is (matplotlib Z = stored Z)",
        line_color="0.20",
        joint_color="C0",
    )
    ax = fig.add_subplot(1, 2, 2, projection="3d")
    _draw_frame(
        ax,
        yup,
        elev=18.0,
        azim=-90.0,
        title="Y-up remap (x, z, y)",
        line_color="0.20",
        joint_color="C1",
    )
    fig.suptitle(
        "If the left panel is a standing person and the right panel is lying on its side, "
        "this dump is Z-up (joint 0 z ≈ pelvis height in mm).",
        fontsize=9,
    )
    return _save(fig, dest)


def _fig_angle_traces(seq: np.ndarray, dest: Path, title: str) -> Path:
    t = np.arange(seq.shape[0])
    # Subsample long traces so the PNG stays small.
    step = max(1, seq.shape[0] // 2000)
    t = t[::step]
    x = seq[::step]
    n = len(TRACE_JOINTS)
    fig, axes = plt.subplots(n, 1, figsize=(10.5, 1.55 * n), sharex=True)
    if n == 1:
        axes = [axes]
    for ax, j in zip(axes, TRACE_JOINTS):
        ax.plot(t, x[:, j, 0], lw=0.8, label="ch0")
        ax.plot(t, x[:, j, 1], lw=0.8, label="ch1")
        ax.plot(t, x[:, j, 2], lw=0.8, label="ch2")
        ax.axhline(180.0, color="0.6", lw=0.6, ls="--")
        ax.axhline(-180.0, color="0.6", lw=0.6, ls="--")
        ax.set_ylabel(H36M17_JOINT_NAMES[j], fontsize=8)
        ax.grid(True, alpha=0.25)
        ax.tick_params(labelsize=7)
    axes[0].legend(loc="upper right", fontsize=7, ncol=3)
    axes[-1].set_xlabel("frame")
    fig.suptitle(title, fontsize=10)
    return _save(fig, dest)


def _fig_bone_length(seq: np.ndarray, fk: np.ndarray, dest: Path) -> Path:
    bones = ((0, 7, "pelvis–spine"), (1, 2, "r hip–knee"), (2, 3, "r knee–foot"))
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.1), sharey=False)
    raw_lens = _bone_lengths(seq)
    # FK may be subsampled; compare on its own time axis.
    fk_lens = _bone_lengths(fk)
    for ax, (i, j, name) in zip(axes, bones):
        key = f"{i}-{j}"
        ax.plot(raw_lens[key], lw=0.7, label="raw as xyz", color="C3")
        ax.plot(
            np.linspace(0, seq.shape[0] - 1, num=fk.shape[0]),
            fk_lens[key],
            lw=1.0,
            label="H36M FK",
            color="C0",
        )
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("frame", fontsize=8)
        ax.set_ylabel("length", fontsize=8)
        ax.grid(True, alpha=0.25)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=7)
    fig.suptitle(
        "Rigid bones have near-constant length. High variation in 'raw as xyz' "
        "means the stored arrays are not Cartesian joints.",
        fontsize=9,
    )
    return _save(fig, dest)


def _fig_floor_trajectory(seq: np.ndarray, dest: Path, action: str) -> Path:
    xy = seq[:, 0, :2]
    z = seq[:, 0, 2]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    axes[0].plot(xy[:, 0], xy[:, 1], lw=0.8, color="0.2")
    axes[0].scatter(xy[0, 0], xy[0, 1], s=18, c="C2", zorder=3, label="start")
    axes[0].scatter(xy[-1, 0], xy[-1, 1], s=18, c="C3", zorder=3, label="end")
    axes[0].set_aspect("equal", adjustable="datalim")
    axes[0].set_xlabel("root X (mm)")
    axes[0].set_ylabel("root Y (mm)")
    axes[0].set_title(f"{action} floor path")
    axes[0].legend(fontsize=7)
    axes[0].grid(True, alpha=0.25)
    axes[1].plot(z, lw=0.8, color="C0")
    axes[1].set_xlabel("frame")
    axes[1].set_ylabel("root Z (mm)")
    axes[1].set_title("pelvis height")
    axes[1].grid(True, alpha=0.25)
    return _save(fig, dest)


def _fig_pelvis_height(split: ParsedSplit, dest: Path) -> Path | None:
    if split.actions is None or len(split) == 0:
        return None
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    for i, pose in enumerate(split.poses):
        z = np.asarray(pose, dtype=np.float32)[:, 0, 2]
        step = max(1, z.shape[0] // 800)
        ax.plot(z[::step], lw=0.7, alpha=0.85, label=str(split.actions[i]))
    ax.set_xlabel("frame (subsampled)")
    ax.set_ylabel("joint 0 Z (mm)")
    ax.set_title(f"{split.split}: pelvis height by sequence (joint 0 channel 2)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=6, ncol=3, loc="lower right")
    return _save(fig, dest)


def _fig_histograms(split: ParsedSplit, dest: Path, max_seq: int = 8) -> Path | None:
    if len(split) == 0:
        return None
    chunks = [np.asarray(p, dtype=np.float32) for p in split.poses[:max_seq]]
    x = np.concatenate(chunks, axis=0)
    panels = (
        (0, 2, "joint 0 ch2 (pelvis height?)"),
        (2, 0, "r_knee ch0 (typical angle?)"),
        (1, 2, "r_hip ch2 (unwrapped heading?)"),
        (11, 0, "l_shoulder ch0 (unwrapped twist?)"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.4))
    for ax, (j, c, title) in zip(axes.ravel(), panels):
        vals = x[:, j, c]
        ax.hist(vals, bins=80, color="0.35", range=(float(np.percentile(vals, 0.5)), float(np.percentile(vals, 99.5))))
        ax.axvline(180.0, color="C3", lw=0.8, ls="--")
        ax.axvline(-180.0, color="C3", lw=0.8, ls="--")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("value")
        ax.set_ylabel("count")
        ax.tick_params(labelsize=7)
    fig.suptitle(
        f"{split.split}: value histograms on the first {min(max_seq, len(split))} sequences. "
        "Dashed lines at ±180°.",
        fontsize=10,
    )
    return _save(fig, dest)


def visualize_sequence(
    split: ParsedSplit,
    index: int,
    out_dir: str | Path,
    *,
    n_fk_frames: int = 160,
    n_strip: int = 5,
) -> list[Path]:
    meta = split.sequence_meta(index)
    seq = np.asarray(split.poses[index], dtype=np.float32)
    action = meta["action"] or f"label{meta['label']}"
    slug = f"{split.split}_{index:03d}_{action}".replace(" ", "")
    dest_dir = Path(out_dir).expanduser().resolve() / slug
    dest_dir.mkdir(parents=True, exist_ok=True)

    fk_idx = _even_indices(seq.shape[0], n_fk_frames)
    is_xyz = split.representation == "xyz"
    if is_xyz:
        xyz = seq[fk_idx]
    else:
        xyz = _fk_xyz(seq[fk_idx], max_frames=int(fk_idx.shape[0]))
    mid = int(xyz.shape[0] // 2)
    strip = _even_indices(xyz.shape[0], n_strip)
    orig_times = [int(fk_idx[int(i)]) for i in strip]

    written: list[Path] = []
    if not is_xyz:
        written.append(
            _fig_raw_vs_fk(
                seq[int(fk_idx[mid])],
                xyz[mid],
                dest_dir / "raw_as_xyz_vs_fk.png",
                frame_label=f"frame {int(fk_idx[mid])}",
            )
        )
        approx_mid = (
            approx_fk17_torch(torch.from_numpy(seq[int(fk_idx[mid]) : int(fk_idx[mid]) + 1]))
            .numpy()[0]
        )
        written.append(
            _fig_approx_vs_canonical(
                approx_mid,
                xyz[mid],
                dest_dir / "approx_vs_canonical_fk.png",
                frame_label=f"frame {int(fk_idx[mid])}",
            )
        )
    kind = "H36M xyz" if is_xyz else "H36M FK"
    written.append(
        _fig_fk_multiview(
            xyz,
            strip,
            orig_times,
            dest_dir / "fk_multiview.png",
            title=(
                f"{slug}  subject={meta['subject']}  T={meta['T']}  "
                f"{kind}, per-frame root-XY centred, shared axis limits"
            ),
        )
    )
    written.append(_fig_axis_convention(xyz, mid, dest_dir / "fk_axis_convention.png"))
    written.append(
        _fig_angle_traces(
            seq,
            dest_dir / "angle_traces.png",
            title=(
                f"{slug}: joint xyz (mm) over time"
                if is_xyz
                else f"{slug}: joint channels over time (dashed = ±180°)"
            ),
        )
    )
    written.append(_fig_bone_length(seq, xyz, dest_dir / "bone_length.png"))
    written.append(_fig_floor_trajectory(seq, dest_dir / "floor_trajectory.png", action=str(action)))
    return written


def visualize_parsed_split(
    data_root: str | Path,
    split: str,
    out_dir: str | Path,
    *,
    indices: Iterable[int] | None = None,
) -> list[Path]:
    loaded = load_parsed_split(data_root, split)
    dest = Path(out_dir).expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    pelvis = _fig_pelvis_height(loaded, dest / f"{split}_pelvis_height.png")
    if pelvis is not None:
        written.append(pelvis)
    hist = _fig_histograms(loaded, dest / f"{split}_joint_histograms.png")
    if hist is not None:
        written.append(hist)

    if indices is None:
        if split == "val" and loaded.representation == "xyz" and len(loaded) > max(DEFAULT_VAL_INDICES_XYZ):
            pick = list(DEFAULT_VAL_INDICES_XYZ)
        elif split == "val" and len(loaded) > max(DEFAULT_VAL_INDICES):
            pick = list(DEFAULT_VAL_INDICES)
        else:
            pick = list(range(min(5, len(loaded))))
    else:
        pick = [int(i) for i in indices]
    pick = [i for i in pick if 0 <= i < len(loaded)]
    for i in pick:
        print(f"  visualizing {split}[{i}] T={loaded.poses[i].shape[0]}", flush=True)
        written.extend(visualize_sequence(loaded, i, dest))
    return written
