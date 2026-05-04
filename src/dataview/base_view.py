from __future__ import annotations

from abc import ABC
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np


class BaseView(ABC):
    """
    Base class for 3D posture visualization.

    Required capabilities:
    - Single frame 3D view + export with viewpoint
    - Sequence frame-by-frame export
    - Comparative frame overlap view in two colors
    """

    def __init__(self, name: str, edges: Iterable[tuple[int, int]]) -> None:
        self.name = name
        self.edges = list(edges)

    @staticmethod
    def _validate_frame(frame: np.ndarray) -> np.ndarray:
        arr = np.asarray(frame, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise ValueError(f"Expected frame shape [J, 3], got {arr.shape}")
        return arr

    @staticmethod
    def _validate_sequence(sequence: np.ndarray) -> np.ndarray:
        arr = np.asarray(sequence, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected sequence shape [T, J, 3], got {arr.shape}")
        return arr

    @staticmethod
    def _set_axes_equal(ax: plt.Axes) -> None:
        x_limits = ax.get_xlim3d()
        y_limits = ax.get_ylim3d()
        z_limits = ax.get_zlim3d()

        x_range = abs(x_limits[1] - x_limits[0])
        y_range = abs(y_limits[1] - y_limits[0])
        z_range = abs(z_limits[1] - z_limits[0])
        radius = 0.5 * max(x_range, y_range, z_range)

        x_mid = float(np.mean(x_limits))
        y_mid = float(np.mean(y_limits))
        z_mid = float(np.mean(z_limits))

        ax.set_xlim3d([x_mid - radius, x_mid + radius])
        ax.set_ylim3d([y_mid - radius, y_mid + radius])
        ax.set_zlim3d([z_mid - radius, z_mid + radius])

    @staticmethod
    def _apply_view(ax: plt.Axes, viewpoint: tuple[float, float]) -> None:
        elev, azim = viewpoint
        ax.view_init(elev=elev, azim=azim)
        ax.set_proj_type("ortho")

    def _draw_skeleton(
        self,
        ax: plt.Axes,
        frame: np.ndarray,
        color: str,
        linewidth: float = 2.0,
        alpha: float = 1.0,
    ) -> None:
        joints = frame.shape[0]
        for i, j in self.edges:
            if i < joints and j < joints:
                ax.plot(
                    [frame[i, 0], frame[j, 0]],
                    [frame[i, 1], frame[j, 1]],
                    [frame[i, 2], frame[j, 2]],
                    color=color,
                    linewidth=linewidth,
                    alpha=alpha,
                )

    def _save_or_show(
        self, fig: plt.Figure, output_path: str | Path | None, show: bool
    ) -> None:
        if output_path is not None:
            out = Path(output_path).expanduser().resolve()
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=160)
        if show:
            plt.show()
        plt.close(fig)

    def view_single_frame(
        self,
        frame: np.ndarray,
        output_path: str | Path | None = None,
        viewpoint: tuple[float, float] = (0.0, -90.0),
        title: str = "Single Frame View",
        color: str = "tab:blue",
        show: bool = False,
    ) -> None:
        frame_arr = self._validate_frame(frame)
        fig = plt.figure(figsize=(6, 6))
        ax = fig.add_subplot(111, projection="3d")

        self._draw_skeleton(ax=ax, frame=frame_arr, color=color, linewidth=2.0)
        ax.set_title(title)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.grid(True, alpha=0.25)
        self._apply_view(ax, viewpoint)
        self._set_axes_equal(ax)
        fig.tight_layout()
        self._save_or_show(fig=fig, output_path=output_path, show=show)

    def export_sequence_frames(
        self,
        sequence: np.ndarray,
        dst_dir: str | Path,
        viewpoint: tuple[float, float] = (0.0, -90.0),
        prefix: str = "frame",
        color: str = "tab:blue",
        show: bool = False,
    ) -> list[Path]:
        seq = self._validate_sequence(sequence)
        out_dir = Path(dst_dir).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        output_files: list[Path] = []
        for t in range(seq.shape[0]):
            out = out_dir / f"{prefix}_{t:04d}.png"
            self.view_single_frame(
                frame=seq[t],
                output_path=out,
                viewpoint=viewpoint,
                title=f"{self.name} Frame {t}",
                color=color,
                show=show and t == 0,
            )
            output_files.append(out)
        return output_files

    def view_comparative_frame(
        self,
        frame_a: np.ndarray,
        frame_b: np.ndarray,
        output_path: str | Path | None = None,
        viewpoint: tuple[float, float] = (0.0, -90.0),
        title: str = "Comparative Frame View",
        color_a: str = "red",
        color_b: str = "blue",
        show: bool = False,
    ) -> None:
        a = self._validate_frame(frame_a)
        b = self._validate_frame(frame_b)
        if a.shape != b.shape:
            raise ValueError(f"Frame shape mismatch: {a.shape} vs {b.shape}")

        fig = plt.figure(figsize=(6, 6))
        ax = fig.add_subplot(111, projection="3d")
        self._draw_skeleton(ax=ax, frame=a, color=color_a, linewidth=2.2, alpha=0.95)
        self._draw_skeleton(ax=ax, frame=b, color=color_b, linewidth=2.2, alpha=0.95)
        ax.set_title(title)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.grid(True, alpha=0.25)
        self._apply_view(ax, viewpoint)
        self._set_axes_equal(ax)
        fig.tight_layout()
        self._save_or_show(fig=fig, output_path=output_path, show=show)
