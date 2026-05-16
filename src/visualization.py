from __future__ import annotations

from pathlib import Path

import matplotlib

# Use a non-interactive backend for headless environments.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Human3.6M 17-joint connectivity (compact 0…16 order).
# Joint names / full-32 indices: https://www.stubbornhuang.com/529/
H36M_17_EDGES = [
    (0, 1),
    (1, 2),
    (2, 3),
    (0, 4),
    (4, 5),
    (5, 6),
    (0, 7),
    (7, 8),
    (8, 9),
    (9, 10),
    (8, 11),
    (11, 12),
    (12, 13),
    (8, 14),
    (14, 15),
    (15, 16),
]

# Edge categories for style control.
TORSO_EDGES = {(0, 7), (7, 8), (8, 9), (9, 10)}
LEG_EDGES = {(0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6)}


def _set_axes_equal_3d(ax: plt.Axes) -> None:
    """Set equal scale on all 3D axes."""
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()

    x_range = abs(x_limits[1] - x_limits[0])
    y_range = abs(y_limits[1] - y_limits[0])
    z_range = abs(z_limits[1] - z_limits[0])
    radius = 0.5 * max(x_range, y_range, z_range)

    x_middle = np.mean(x_limits)
    y_middle = np.mean(y_limits)
    z_middle = np.mean(z_limits)

    ax.set_xlim3d([x_middle - radius, x_middle + radius])
    ax.set_ylim3d([y_middle - radius, y_middle + radius])
    ax.set_zlim3d([z_middle - radius, z_middle + radius])


def _draw_shifted_sequence_3d(
    ax: plt.Axes,
    seq: np.ndarray,
    color: str,
    shift_axis: int = 0,
    title: str = "",
    elev: float = 12.0,
    azim: float = -90.0,
) -> None:
    """
    Draw full 3D posture sequence by shifting each frame along one axis.

    Args:
        ax: Matplotlib 3D axis.
        seq: [T, J, 3] sequence.
        color: Single color for this sequence.
        shift_axis: 0=x, 1=y, 2=z axis used to shift frames.
        title: Subplot title.
        elev: Camera elevation angle.
        azim: Camera azimuth angle (front view default: -90).
    """
    t, j, c = seq.shape
    if c != 3:
        raise ValueError(f"Expected 3D coordinates, got C={c}")

    # Compute a robust shift step from body scale.
    body_extent = np.max(seq, axis=(0, 1)) - np.min(seq, axis=(0, 1))
    base_scale = float(np.max(body_extent) + 1e-6)
    shift_step = 0.5 * base_scale

    # Draw a subset of frames to keep the figure readable while still
    # showing sequence progression.
    max_frames_to_draw = 16
    if t <= max_frames_to_draw:
        frame_indices = np.arange(t, dtype=np.int64)
    else:
        frame_indices = np.linspace(0, t - 1, num=max_frames_to_draw, dtype=np.int64)

    # Bone connectivity used for skeleton-line rendering.
    # Fallback to a chain if joint count does not match H36M-17.
    edges = H36M_17_EDGES if j >= 17 else [(idx, idx + 1) for idx in range(j - 1)]

    for draw_idx, frame_idx in enumerate(frame_indices):
        frame = seq[frame_idx].copy()
        frame[:, shift_axis] += draw_idx * shift_step

        # Later frames are more opaque; earlier frames are dashed "ghosts".
        is_last = draw_idx == len(frame_indices) - 1
        alpha = 0.20 + 0.70 * (draw_idx / max(1, len(frame_indices) - 1))
        line_style = "-" if is_last else "--"

        # Draw skeleton bones as line segments between adjacent joints.
        for i, k in edges:
            if i < j and k < j:
                edge = (i, k)
                if edge in TORSO_EDGES or edge in LEG_EDGES:
                    lw = 2.4 if is_last else 1.8
                else:
                    lw = 1.7 if is_last else 1.2
                ax.plot(
                    [frame[i, 0], frame[k, 0]],
                    [frame[i, 1], frame[k, 1]],
                    [frame[i, 2], frame[k, 2]],
                    color=color,
                    alpha=alpha,
                    linewidth=lw,
                    linestyle=line_style,
                )

    # Draw root trajectory to emphasize temporal trend.
    root = seq[:, 0].copy()
    if t <= max_frames_to_draw:
        root_draw = root
        root_shift = np.arange(t, dtype=np.float32)
    else:
        root_draw = root[frame_indices]
        root_shift = np.arange(len(frame_indices), dtype=np.float32)
    root_draw[:, shift_axis] += root_shift * shift_step
    ax.plot(
        root_draw[:, 0],
        root_draw[:, 1],
        root_draw[:, 2],
        color=color,
        alpha=0.9,
        linewidth=1.2,
        linestyle="--",
    )

    ax.set_title(title)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.view_init(elev=elev, azim=azim)
    ax.set_proj_type("ortho")
    ax.grid(True, alpha=0.25)
    _set_axes_equal_3d(ax)


def save_sequence_comparison_png(
    original: np.ndarray,
    reconstructed: np.ndarray,
    output_path: str | Path,
    title: str = "Motion Sequence Comparison",
) -> None:
    """
    Save a side-by-side comparison between original and reconstructed sequences.

    Args:
        original: [T, J, 3] normalized original motion sequence.
        reconstructed: [T, J, 3] reconstructed motion sequence.
        output_path: PNG path in runs/ directory.
        title: Figure title.
    """
    if original.ndim != 3 or reconstructed.ndim != 3:
        raise ValueError("Expected original/reconstructed shape [T, J, 3].")
    if original.shape != reconstructed.shape:
        raise ValueError(
            f"Shape mismatch: original={original.shape}, reconstructed={reconstructed.shape}"
        )
    if original.shape[-1] != 3:
        raise ValueError("Expected last dimension C=3 for XYZ coordinates.")

    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(14, 6))
    fig.suptitle(title)

    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    _draw_shifted_sequence_3d(
        ax=ax1,
        seq=original,
        color="#1f77b4",
        shift_axis=0,
        title="Original Sequence (3D shifted by frame)",
        elev=0.0,
        azim=-90.0,
    )

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    _draw_shifted_sequence_3d(
        ax=ax2,
        seq=reconstructed,
        color="#ff7f0e",
        shift_axis=0,
        title="Reconstructed Sequence (3D shifted by frame)",
        elev=0.0,
        azim=-90.0,
    )

    plt.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
