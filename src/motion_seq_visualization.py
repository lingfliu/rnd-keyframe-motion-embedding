"""
Interactive 3D skeleton playback for Human3.6M-format clips (Human36mDataView, no checkpoint).

Run with no arguments (uses defaults)::

    PYTHONPATH=src python src/motion_seq_visualization.py

Override in code::

    from motion_seq_visualization import view_motion_sequence

    view_motion_sequence(data_root="runs/human36m_parsed", split="val", index=7)

**Stepped playback** (default): click the **plot window** so it has keyboard focus, then
**Enter** / **Space** / **→** / **N** → next frame (wraps); **B** / **←** / **P** → previous; **Q** / **Esc** → close.
Pass ``auto_play=True`` for continuous animation at ``fps``.

**Coordinates:** for poses stored as ``xyz``, ``coordinate_frame='auto'`` permutes stored
``(x, y, z) → (x, z, y)`` so matplotlib’s **Z** matches typical Human3.6M **vertical Y**.

**Viewport:** by default the axis cube is fit from **core** joints only (pelvis, legs, spine,
head—indices 0–10) so **swinging arms don’t stretch** the box and feet no longer look “floating”
in an oversized cube. Use ``viewport_bbox='all_joints'`` to include arms in bounds.

**Skeleton (compact Human3.6M-17):** Each frame is ``[J, 3]`` with ``J == 17``. Lines connect
``(i, j)`` from ``dataview.human36m_view.H36M_CHAIN_EDGES`` (same connectivity as
``visualization.H36M_17_EDGES``). Indexing matches the usual MPII-style layout / full-32 gather
order in ``data_utils.H36M_32_TO_17_INDICES`` (`StubbornHuang summary
<https://www.stubbornhuang.com/529/>`__):

 0 hip · 1–3 right leg · 4–6 left leg · 7–10 spine–thorax–neck–head ·
 11–13 left arm · 14–16 right arm.

``root_relative`` subtracts joint **0** (hip). If ``J != 17`` after loading, visualization raises
an error so mis-parsed NPZ layout does not silently draw the wrong bones.

Batch PNG export (optional)::

    view_motion_sequence(..., export_dir=Path("runs/motion_seq_vis"))
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Literal

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

import numpy as np

from data_utils import canonicalize_pose_sequence, load_split_npz
from dataview import Human36mDataView
from dataview.human36m_view import H36M_CHAIN_EDGES

PoseRep = Literal["auto", "xyz", "raw_angles"]
SpatialAlign = Literal["none", "root_relative"]
CoordFrame = Literal["auto", "as_is", "human36m_camera_yup"]
ViewportBBox = Literal["all_joints", "h36m17_core"]
ManualKeyAction = Literal["next", "prev", "quit", "none"]

# Human3.6M-17: indices 0–10 = pelvis, legs, spine, neck, head (exclude arms for tight box).
H36M17_CORE_JOINT_INDICES: tuple[int, ...] = tuple(range(11))

# Drawing invariants: Human36mDataView connects 16 bones among joints 0..16.
_H36M17_BONE_COUNT = sum(len(es) for es in H36M_CHAIN_EDGES.values())
_H36M17_MAX_INDEX = max(max(i, j) for es in H36M_CHAIN_EDGES.values() for i, j in es)
assert _H36M17_BONE_COUNT == 16 and _H36M17_MAX_INDEX == 16, "H36M_CHAIN_EDGES must cover 17 joints"

_MANUAL_NEXT_KEYS = frozenset({"enter", "return", " ", "right", "n", "down"})
_MANUAL_PREV_KEYS = frozenset({"b", "left", "p", "up"})
_MANUAL_QUIT_KEYS = frozenset({"q", "escape"})


def _manual_key_action(event_key: str | None) -> ManualKeyAction:
    if not event_key:
        return "none"
    k = event_key.lower()
    tail = k.split("+")[-1]
    if tail in _MANUAL_NEXT_KEYS or k in _MANUAL_NEXT_KEYS:
        return "next"
    if tail in _MANUAL_PREV_KEYS or k in _MANUAL_PREV_KEYS:
        return "prev"
    if tail in _MANUAL_QUIT_KEYS or k in _MANUAL_QUIT_KEYS:
        return "quit"
    return "none"


def _apply_plot_coordinate_frame(
    vis_frames: np.ndarray, rep: str, frame: CoordFrame
) -> tuple[np.ndarray, str]:
    """
    Human3.6M Cartesian poses from common pipelines use **Y as vertical** in camera/world
    coordinates; matplotlib 3D defaults read more naturally when **Z is up**. Permute
    ``(x, y, z) -> (x, z, y)`` so the plotted Z axis matches physical height and contact
    phases (e.g. running footfall) read correctly.
    """
    if frame == "as_is":
        return vis_frames, "as_is"
    if frame == "human36m_camera_yup":
        out = np.ascontiguousarray(vis_frames[..., [0, 2, 1]], dtype=np.float32)
        return out, "human36m_camera_yup"
    # auto
    if rep == "xyz":
        out = np.ascontiguousarray(vis_frames[..., [0, 2, 1]], dtype=np.float32)
        return out, "human36m_camera_yup(auto_xyz)"
    return vis_frames, "as_is(auto_raw_angles)"


def _detect_pose_representation(data_root: Path, split: str) -> str:
    split_path = data_root / f"{split}.npz"
    data = np.load(split_path, allow_pickle=True)
    if "pose_representation" in data.files:
        rep_arr = data["pose_representation"]
        if rep_arr.size > 0:
            return str(rep_arr.reshape(-1)[0])
    return "xyz"


def _subtract_root(frame: np.ndarray, root_index: int = 0) -> np.ndarray:
    fr = np.array(frame, dtype=np.float32, copy=True)
    fr -= fr[root_index : root_index + 1]
    return fr


def _validate_vis_frames_match_h36m17_skeleton(vis_frames: np.ndarray) -> None:
    """
    ``Human36mDataView.draw_frame_on_axis`` indexes ``frame[i, :]`` with ``i`` from
    ``H36M_CHAIN_EDGES``; that graph is fixed for **compact Human3.6M-17** (joints 0–16).
    """
    if vis_frames.ndim != 3:
        raise ValueError(f"Expected vis_frames shaped [T, J, 3], got {vis_frames.shape}")
    _, j, c = vis_frames.shape
    if c != 3:
        raise ValueError(f"Expected 3 channels (x,y,z), got last dim {c} for shape {vis_frames.shape}")
    if int(j) != 17:
        raise ValueError(
            "Skeleton drawing is defined only for compact Human3.6M-17 (J=17: hip, two legs, "
            f"spine/head, two arms). Got J={j}. Fix NPZ layout or extend "
            "data_utils.canonicalize_pose_sequence / H36M_32_TO_17_INDICES."
        )


def _global_axis_limits(
    vis_frames: np.ndarray,
    margin: float,
    *,
    joint_indices: tuple[int, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if joint_indices is not None:
        idx = np.asarray(joint_indices, dtype=np.int64)
        if idx.max() >= vis_frames.shape[1]:
            pts = np.asarray(vis_frames, dtype=np.float64).reshape(-1, 3)
        else:
            pts = np.asarray(vis_frames[:, idx, :], dtype=np.float64).reshape(-1, 3)
    else:
        pts = np.asarray(vis_frames, dtype=np.float64).reshape(-1, 3)
    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    span = np.maximum(hi - lo, 1e-6)
    pad = float(margin) * span
    return lo - pad, hi + pad


def _strip_skeleton_artists(ax: plt.Axes) -> None:
    for ln in list(ax.lines):
        ln.remove()
    for coll in list(ax.collections):
        coll.remove()


def _init_3d_motion_viewport(
    ax: plt.Axes,
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    elev: float,
    azim: float,
) -> None:
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_proj_type("ortho")
    ax.grid(True, alpha=0.25)
    ax.set_xlim3d([float(lo[0]), float(hi[0])])
    ax.set_ylim3d([float(lo[1]), float(hi[1])])
    ax.set_zlim3d([float(lo[2]), float(hi[2])])
    ax.set_autoscale_on(False)
    Human36mDataView._set_axes_equal(ax)
    set_box = getattr(ax, "set_box_aspect", None)
    if callable(set_box):
        set_box((1, 1, 1))
    ax.view_init(elev=float(elev), azim=float(azim))


def _draw_skeleton_frame(
    ax: plt.Axes,
    frame: np.ndarray,
    *,
    viewer: Human36mDataView,
    line_color: str,
    joint_color: str,
    linewidth: float,
    title: str,
) -> None:
    viewer.draw_frame_on_axis(
        ax=ax,
        frame=frame,
        line_color=line_color,
        joint_color=joint_color,
        alpha=0.95,
        linewidth=float(linewidth),
        linestyle="-",
    )
    ax.set_title(title)


def _style_axes(
    ax: plt.Axes,
    frame: np.ndarray,
    *,
    viewer: Human36mDataView,
    elev: float,
    azim: float,
    line_color: str,
    joint_color: str,
    linewidth: float,
    title: str,
    lo: np.ndarray,
    hi: np.ndarray,
) -> None:
    """One-shot layout for a fresh axis (e.g. PNG export)."""
    _init_3d_motion_viewport(ax, lo, hi, elev=float(elev), azim=float(azim))
    _draw_skeleton_frame(
        ax,
        frame,
        viewer=viewer,
        line_color=line_color,
        joint_color=joint_color,
        linewidth=linewidth,
        title=title,
    )


def _build_vis_frames(
    *,
    data_root: Path,
    split: str,
    index: int,
    pose_representation: PoseRep,
    spatial_align: SpatialAlign,
    max_frames: int,
) -> tuple[np.ndarray, Human36mDataView, str, int, int, int, int, int, str]:
    rep = (
        _detect_pose_representation(data_root, split)
        if pose_representation == "auto"
        else pose_representation
    )

    poses, labels = load_split_npz(str(data_root), split)
    if len(labels) == 0:
        raise RuntimeError(f"Split '{split}' is empty.")
    idx = max(0, min(int(index), len(poses) - 1))

    seq = canonicalize_pose_sequence(poses[idx], context=f"{split}[{index}]")
    t_orig = int(seq.shape[0])
    seq_rs = seq.copy()

    if rep == "raw_angles":
        seq_xyz = Human36mDataView.angles_sequence_to_xyz(seq_rs)
    else:
        seq_xyz = seq_rs.astype(np.float32, copy=False)

    t_total = seq_xyz.shape[0]
    t_render = t_total if max_frames < 0 else min(t_total, int(max_frames))

    vis_frames = np.empty((t_render,) + seq_xyz.shape[1:], dtype=np.float32)
    for ti in range(t_render):
        f = seq_xyz[ti]
        if spatial_align == "none":
            vis_frames[ti] = np.asarray(f, dtype=np.float32)
        elif spatial_align == "root_relative":
            vis_frames[ti] = _subtract_root(f, 0)
        else:
            raise ValueError(spatial_align)

    viewer = Human36mDataView()
    lbl = int(labels[idx]) if idx < len(labels) else -1
    align_note = {"none": "", "root_relative": " · root-relative"}[spatial_align]
    return vis_frames, viewer, rep, idx, lbl, t_orig, t_total, t_render, align_note


def view_motion_sequence(
    *,
    data_root: str | Path = "runs/human36m_parsed",
    split: str = "val",
    index: int = 4,
    seq_len: int = 96,
    pose_representation: PoseRep = "auto",
    spatial_align: SpatialAlign = "root_relative",
    max_frames: int = -1,
    auto_play: bool = False,
    fps: float = 24.0,
    view_elev: float = 22.0,
    view_azim: float = -120.0,
    line_color: str = "darkgreen",
    joint_color: str = "darkgreen",
    linewidth: float = 2.4,
    view_margin: float = 0.06,
    export_dir: str | Path | None = None,
    coordinate_frame: CoordFrame = "auto",
    viewport_bbox: ViewportBBox = "h36m17_core",
) -> None:
    """
    Play a clip in a matplotlib window, or write PNGs + manifest if ``export_dir`` is set.

    **Viewer** (no ``export_dir``): by default, **click the plot window** and use the keyboard
    (Enter / Space / arrows / n·p·b·q as in the module docstring). Set ``auto_play=True`` for
    ``FuncAnimation`` at ``fps``.

    For a window, use a GUI matplotlib backend (default on macOS/Windows); ``MPLBACKEND=Agg`` only supports export.

    ``coordinate_frame``: see module docstring; ``auto`` remaps stored ``xyz`` to plot with Z as height.

    ``viewport_bbox``: ``h36m17_core`` (default) fits the cube from joints 0–10 only so arm swing
    does not dominate axis limits; ``all_joints`` uses every joint.
    """
    data_root = Path(data_root).expanduser().resolve()
    want_window = export_dir is None
    if want_window and mpl.get_backend().lower() == "agg":
        raise RuntimeError(
            "Interactive viewing needs a GUI matplotlib backend; backend is Agg. "
            "Unset MPLBACKEND, or set e.g. MPLBACKEND=TkAgg, or pass export_dir=... to write PNGs."
        )

    (
        vis_frames,
        viewer,
        rep,
        idx,
        lbl,
        t_orig,
        t_total,
        t_render,
        align_note,
    ) = _build_vis_frames(
        data_root=data_root,
        split=split,
        index=index,
        pose_representation=pose_representation,
        spatial_align=spatial_align,
        max_frames=max_frames,
    )

    vis_frames, coord_applied = _apply_plot_coordinate_frame(vis_frames, rep, coordinate_frame)
    _validate_vis_frames_match_h36m17_skeleton(vis_frames)

    j_core = None
    if viewport_bbox == "h36m17_core" and vis_frames.shape[1] >= len(H36M17_CORE_JOINT_INDICES):
        j_core = H36M17_CORE_JOINT_INDICES

    if export_dir is not None:
        out = Path(export_dir).expanduser().resolve()
        out.mkdir(parents=True, exist_ok=True)
        lo_g, hi_g = _global_axis_limits(vis_frames, float(view_margin), joint_indices=j_core)
        for ti in range(t_render):
            fig = plt.figure(figsize=(6, 6))
            ax = fig.add_subplot(111, projection="3d")
            _style_axes(
                ax,
                vis_frames[ti],
                viewer=viewer,
                elev=view_elev,
                azim=view_azim,
                line_color=line_color,
                joint_color=joint_color,
                linewidth=linewidth,
                title=f"{split}[{idx}] frame {ti}/{t_render - 1} label={lbl}{align_note}",
                lo=lo_g,
                hi=hi_g,
            )
            fig.tight_layout()
            fig.savefig(out / f"{ti:04d}.png", dpi=160)
            plt.close(fig)

        meta = {
            "split": split,
            "index": idx,
            "label": lbl,
            "pose_representation": rep,
            "spatial_align": spatial_align,
            "coordinate_frame": coordinate_frame,
            "coordinate_frame_applied": coord_applied,
            "viewport_bbox": viewport_bbox,
            "t_orig": t_orig,
            "t_resampled": t_total,
            "t_render": t_render,
            "seq_len_requested": seq_len,
            "output_dir": str(out),
            "interactive": False,
        }
        (out / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(
            f"Saved {t_render} frames under {out} "
            f"(pose_representation={rep}, spatial_align={spatial_align})."
        )
        return

    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection="3d")

    lo_g, hi_g = _global_axis_limits(vis_frames, float(view_margin), joint_indices=j_core)
    scene_ready = [False]

    def redraw(frame_idx: int) -> None:
        title = f"{split}[{idx}] frame {frame_idx}/{t_render - 1} label={lbl}{align_note}"
        if not scene_ready[0]:
            _init_3d_motion_viewport(
                ax,
                lo_g,
                hi_g,
                elev=float(view_elev),
                azim=float(view_azim),
            )
            _draw_skeleton_frame(
                ax,
                vis_frames[frame_idx],
                viewer=viewer,
                line_color=line_color,
                joint_color=joint_color,
                linewidth=linewidth,
                title=title,
            )
            scene_ready[0] = True
        else:
            _strip_skeleton_artists(ax)
            _draw_skeleton_frame(
                ax,
                vis_frames[frame_idx],
                viewer=viewer,
                line_color=line_color,
                joint_color=joint_color,
                linewidth=linewidth,
                title=title,
            )

    if auto_play:
        fps_v = float(fps) if float(fps) > 1e-6 else 24.0
        interval_ms = max(5.0, 1000.0 / fps_v)
        _ = FuncAnimation(fig, redraw, frames=t_render, interval=interval_ms, repeat=True, blit=False)
        plt.show(block=True)
    else:
        frame_i = [0]

        def on_key(event: object) -> None:
            act = _manual_key_action(getattr(event, "key", None))
            if act == "none":
                return
            if act == "quit":
                plt.close(fig)
                return
            if act == "prev":
                frame_i[0] = (frame_i[0] - 1) % t_render
            else:
                frame_i[0] = (frame_i[0] + 1) % t_render
            redraw(frame_i[0])
            fig.canvas.draw_idle()

        fig.canvas.mpl_connect("key_press_event", on_key)
        redraw(frame_i[0])
        mgr = getattr(fig.canvas, "manager", None)
        st = getattr(mgr, "set_window_title", None) if mgr is not None else None
        if callable(st):
            st("Motion — focus me: Enter/Space→next · B/←→prev · Q→quit")
        print(
            "Focus the plot window, then keyboard: Enter/Space/→/N = next · B/←/P = prev · Q/Esc = quit",
            file=sys.stderr,
        )
        plt.show(block=True)

    print(f"Viewer closed (pose_representation={rep}, spatial_align={spatial_align}).")


if __name__ == "__main__":
    try:
        view_motion_sequence()
    except RuntimeError as e:
        print(str(e), file=sys.stderr)
        sys.exit(1)
