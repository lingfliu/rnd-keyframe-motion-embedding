from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from data_utils import load_split_npz
from dataview.base_view import BaseView


# Human3.6M 17-joint **compact** indices (edges below follow this order).
# Each joint's Human3.6M **full 32-array** index is in parentheses (dataset keypoint id).
# Table: https://www.stubbornhuang.com/529/ — gather order matches data_utils.H36M_32_TO_17_INDICES.
#
# 0 hip(0), 1 rhip(1), 2 rknee(2), 3 rfoot(3), 4 lhip(6), 5 lknee(7), 6 lfoot(8),
# 7 spine(12), 8 thorax(13), 9 neck(14), 10 head(15),
# 11 lshoulder(17), 12 lelbow(18), 13 lwrist(19), 14 rshoulder(25), 15 relbow(26), 16 rwrist(27)
H36M_CHAIN_EDGES = {
    # 脊柱链
    "spine": [(0, 7), (7, 8), (8, 9), (9, 10)],
    # Left arm: thorax(8) → lshoulder(11) → lelbow(12) → lwrist(13)
    "left_arm": [(8, 11), (11, 12), (12, 13)],
    # Right arm: thorax(8) → rshoulder(14) → relbow(15) → rwrist(16)
    "right_arm": [(8, 14), (14, 15), (15, 16)],
    # 左腿链: 骨盆(0) -> 左髋(4) -> 左膝(5) -> 左踝(6)
    "left_leg": [(0, 4), (4, 5), (5, 6)],
    # 右腿链: 骨盆(0) -> 右髋(1) -> 右膝(2) -> 右踝(3)
    "right_leg": [(0, 1), (1, 2), (2, 3)],
}


class Human36mDataView(BaseView):
    """Viewer implementation for Human3.6M skeleton topology."""

    def __init__(self) -> None:
        # Keep flattened edges for compatibility, but rendering uses chain map above.
        flat_edges = [e for chain in H36M_CHAIN_EDGES.values() for e in chain]
        super().__init__(name="Human3.6M", edges=flat_edges)

    def load_sequence_sample(
        self,
        data_root: str | Path,
        split: str = "val",
        index: int = 0,
        seq_len: int | None = None,
    ) -> np.ndarray:
        """
        Load one sequence sample from prepared Human3.6M split files.

        Args:
            data_root: Directory containing train/val/test .npz files.
            split: One of train/val/test.
            index: Sequence index in the selected split.
            seq_len: Optional target length. If set, uses MotionSplitDataset
                resampling/normalization behavior to match training inputs.
        """
        root = Path(data_root).expanduser().resolve()
        split_path = root / f"{split}.npz"
        data = np.load(split_path, allow_pickle=True)
        pose_representation = "xyz"
        if "pose_representation" in data.files:
            rep_arr = data["pose_representation"]
            if rep_arr.size > 0:
                pose_representation = str(rep_arr.reshape(-1)[0])

        poses, labels = load_split_npz(data_root, split)
        if len(labels) == 0:
            raise RuntimeError(f"Split '{split}' is empty under {data_root}.")
        idx = max(0, min(int(index), len(labels) - 1))

        seq = np.asarray(poses[idx], dtype=np.float32)
        if pose_representation == "raw_angles":
            seq = self.angles_sequence_to_xyz(seq)
        if seq_len is None:
            return seq
        return self._resample_to_length(seq, target_len=int(seq_len))

    @staticmethod
    def angles_sequence_to_xyz(seq_angles: np.ndarray) -> np.ndarray:
        """Public converter used by visualization and training pipelines."""
        return Human36mDataView._angles_sequence_to_xyz(seq_angles)

    @staticmethod
    def _euler_xyz_to_matrix(angles_deg: np.ndarray) -> np.ndarray:
        ax, ay, az = np.deg2rad(angles_deg.astype(np.float64))
        cx, sx = math.cos(ax), math.sin(ax)
        cy, sy = math.cos(ay), math.sin(ay)
        cz, sz = math.cos(az), math.sin(az)
        rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
        ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
        rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
        return rz @ ry @ rx

    @staticmethod
    def _angles_sequence_to_xyz(seq_angles: np.ndarray) -> np.ndarray:
        """
        Convert [T, 17, 3] raw angle-like representation to approximate XYZ joints
        using a fixed kinematic tree and forward-kinematics style accumulation.
        """
        t, j, c = seq_angles.shape
        if j < 17 or c != 3:
            raise ValueError(f"Expected raw angles shape [T,17,3], got {seq_angles.shape}")

        # Parent map aligned with reference topology.
        parent = {
            0: -1,
            7: 0,
            8: 7,
            9: 8,
            10: 9,
            11: 8,
            12: 11,
            13: 12,
            14: 8,
            15: 14,
            16: 15,
            4: 0,
            5: 4,
            6: 5,
            1: 0,
            2: 1,
            3: 2,
        }
        order = [0, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 4, 5, 6, 1, 2, 3]

        # Canonical bone directions and lengths (approximate Human3.6M proportions).
        # Vectors are defined in each joint's local coordinate frame.
        bone_vec = {
            (0, 7): np.array([0.0, 0.0, 1.0]),
            (7, 8): np.array([0.0, 0.0, 1.0]),
            (8, 9): np.array([0.0, 0.0, 1.0]),
            (9, 10): np.array([0.0, 0.0, 1.0]),
            (8, 11): np.array([1.0, 0.0, 0.0]),
            (11, 12): np.array([1.0, 0.0, -0.3]),
            (12, 13): np.array([1.0, 0.0, -0.2]),
            (8, 14): np.array([-1.0, 0.0, 0.0]),
            (14, 15): np.array([-1.0, 0.0, -0.3]),
            (15, 16): np.array([-1.0, 0.0, -0.2]),
            (0, 4): np.array([0.45, 0.0, -1.0]),
            (4, 5): np.array([0.0, 0.0, -1.0]),
            (5, 6): np.array([0.0, 0.0, -1.0]),
            (0, 1): np.array([-0.45, 0.0, -1.0]),
            (1, 2): np.array([0.0, 0.0, -1.0]),
            (2, 3): np.array([0.0, 0.0, -1.0]),
        }
        bone_len = {
            (0, 7): 120.0,
            (7, 8): 110.0,
            (8, 9): 80.0,
            (9, 10): 80.0,
            (8, 11): 120.0,
            (11, 12): 130.0,
            (12, 13): 120.0,
            (8, 14): 120.0,
            (14, 15): 130.0,
            (15, 16): 120.0,
            (0, 4): 95.0,
            (4, 5): 210.0,
            (5, 6): 210.0,
            (0, 1): 95.0,
            (1, 2): 210.0,
            (2, 3): 210.0,
        }

        xyz = np.zeros((t, 17, 3), dtype=np.float32)
        for ti in range(t):
            angles = seq_angles[ti]
            pos = np.zeros((17, 3), dtype=np.float64)
            rot = [np.eye(3, dtype=np.float64) for _ in range(17)]

            # Root uses translation-like component from raw data.
            pos[0] = angles[0]
            rot[0] = Human36mDataView._euler_xyz_to_matrix(angles[0] * 0.0)

            for node in order[1:]:
                p = parent[node]
                local_r = Human36mDataView._euler_xyz_to_matrix(angles[node])
                rot[node] = rot[p] @ local_r
                edge = (p, node)
                direction = bone_vec[edge] / (np.linalg.norm(bone_vec[edge]) + 1e-8)
                # Standard FK recursion: translate by parent orientation, then update local rotation.
                offset = rot[p] @ (direction * bone_len[edge])
                pos[node] = pos[p] + offset

            xyz[ti] = pos.astype(np.float32)
        return xyz

    @staticmethod
    def _resample_to_length(sequence: np.ndarray, target_len: int) -> np.ndarray:
        t, j, c = sequence.shape
        if t == target_len:
            return sequence
        if t <= 1:
            return np.repeat(sequence, target_len, axis=0)
        src = np.linspace(0, t - 1, num=target_len)
        left = np.floor(src).astype(np.int64)
        right = np.clip(left + 1, 0, t - 1)
        alpha = (src - left)[:, None, None].astype(np.float32)
        return (1.0 - alpha) * sequence[left] + alpha * sequence[right]

    def _draw_human36m_skeleton(
        self,
        ax: plt.Axes,
        frame: np.ndarray,
        line_color: str = "black",
        joint_color: str = "red",
        alpha: float = 1.0,
        linewidth: float = 2.2,
        linestyle: str = "-",
    ) -> None:
        joints = frame.shape[0]
        for chain_edges in H36M_CHAIN_EDGES.values():
            for i, j in chain_edges:
                if i < joints and j < joints:
                    ax.plot(
                        [frame[i, 0], frame[j, 0]],
                        [frame[i, 1], frame[j, 1]],
                        [frame[i, 2], frame[j, 2]],
                        color=line_color,
                        linewidth=linewidth,
                        linestyle=linestyle,
                        alpha=alpha,
                    )
        # Draw joints explicitly as red markers, like reference figure.
        ax.scatter(
            frame[:, 0],
            frame[:, 1],
            frame[:, 2],
            c=joint_color,
            s=36,
            depthshade=False,
            alpha=alpha,
        )

    def draw_frame_on_axis(
        self,
        ax: plt.Axes,
        frame: np.ndarray,
        line_color: str = "black",
        joint_color: str = "red",
        alpha: float = 1.0,
        linewidth: float = 2.2,
        linestyle: str = "-",
    ) -> None:
        """
        Public helper so other scripts (e.g., visualization_v2) can reuse
        the exact Human3.6M chain topology and color rules.
        """
        frame_arr = self._validate_frame(frame)
        self._draw_human36m_skeleton(
            ax=ax,
            frame=frame_arr,
            line_color=line_color,
            joint_color=joint_color,
            alpha=alpha,
            linewidth=linewidth,
            linestyle=linestyle,
        )

    def view_single_frame(
        self,
        frame: np.ndarray,
        output_path: str | Path | None = None,
        viewpoint: tuple[float, float] = (0.0, -90.0),
        title: str = "Single Frame View",
        color: str = "tab:blue",
        show: bool = False,
    ) -> None:
        # `color` is intentionally ignored to preserve chain-specific colors.
        frame_arr = self._validate_frame(frame)
        fig = plt.figure(figsize=(6, 6))
        ax = fig.add_subplot(111, projection="3d")
        self._draw_human36m_skeleton(ax=ax, frame=frame_arr, alpha=0.98, linewidth=2.4)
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
        # `color` is intentionally ignored to preserve chain-specific colors.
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
        # Use chain colors for topology identity; distinguish frames by style.
        a = self._validate_frame(frame_a)
        b = self._validate_frame(frame_b)
        if a.shape != b.shape:
            raise ValueError(f"Frame shape mismatch: {a.shape} vs {b.shape}")

        fig = plt.figure(figsize=(6, 6))
        ax = fig.add_subplot(111, projection="3d")
        self._draw_human36m_skeleton(
            ax=ax,
            frame=a,
            line_color=color_a,
            joint_color=color_a,
            alpha=0.95,
            linewidth=2.4,
            linestyle="-",
        )
        self._draw_human36m_skeleton(
            ax=ax,
            frame=b,
            line_color=color_b,
            joint_color=color_b,
            alpha=0.55,
            linewidth=2.0,
            linestyle="--",
        )
        ax.set_title(title + " (solid=frame_a, dashed=frame_b)")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.grid(True, alpha=0.25)
        self._apply_view(ax, viewpoint)
        self._set_axes_equal(ax)
        fig.tight_layout()
        self._save_or_show(fig=fig, output_path=output_path, show=show)
