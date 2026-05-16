from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

# Gather 17 body joints from Human3.6M's 32-joint (array index) layout into **compact 0…16**
# order used by this repo (MPII-style topology). Original 32-array indices per joint:
#   0 hip, 1–3 r-leg, 6–8 l-leg, 12 spine, 13 thorax, 14 neck, 15 head,
#   17–19 l-arm, 25–27 r-arm.
# Reference: https://www.stubbornhuang.com/529/
H36M_32_TO_17_INDICES: tuple[int, ...] = (
    0,
    1,
    2,
    3,
    6,
    7,
    8,
    12,
    13,
    14,
    15,
    17,
    18,
    19,
    25,
    26,
    27,
)


def _h36m_32_to_canonical_17(x: np.ndarray) -> np.ndarray:
    """If ``x`` is ``[T, 32, 3]``, gather to ``[T, 17, 3]``; otherwise return ``x`` unchanged."""
    if x.ndim != 3 or x.shape[2] != 3:
        return x
    if int(x.shape[1]) != 32:
        return x
    idx = np.asarray(H36M_32_TO_17_INDICES, dtype=np.int64)
    return np.ascontiguousarray(x[:, idx, :])


def canonicalize_pose_sequence(seq: np.ndarray, *, context: str = "pose") -> np.ndarray:
    """
    Normalize a single motion clip to ``float32`` ``[T, J, 3]`` with **compact Human3.6M-17**
    joint order (``J == 17`` after this call when input was 17 or 32 joints).

    Accepts:
    - ``[T, J, 3]`` — if ``J == 32`` (full H36M), re-index to 17 via
      :data:`H36M_32_TO_17_INDICES`; else returned as ``float32`` (e.g. ``J == 17``).
    - ``[T, 3, J]`` — channels-first → ``[T, J, 3]``, then 32→17 when ``J == 32``.
    - ``[T, 51]`` — flattened 17 joints → ``[T, 17, 3]``.
    - ``[T, 96]`` — flattened 32 joints → ``[T, 32, 3]`` → 17 compact.
    - ``[T, J*3]`` — reshape to ``[T, J, 3]``, then 32→17 when ``J == 32``.
    """
    x = np.asarray(seq, dtype=np.float32)
    if x.ndim == 2:
        t, last = x.shape
        if last == 51:
            return x.reshape(t, 17, 3)
        if last == 96:
            return _h36m_32_to_canonical_17(x.reshape(t, 32, 3))
        if last % 3 != 0:
            raise ValueError(
                f"{context}: 2D sequences need last dimension 51, 96, or a multiple of 3, got {x.shape}"
            )
        x = x.reshape(t, last // 3, 3)
    elif x.ndim != 3:
        raise ValueError(f"{context}: expected 2D or 3D array, got shape {x.shape}")
    else:
        t, a, b = x.shape
        if b == 3:
            pass
        elif a == 3:
            x = np.transpose(x, (0, 2, 1))
        else:
            raise ValueError(
                f"{context}: cannot infer layout from shape {x.shape}; "
                "expected [T, J, 3] or [T, 3, J]"
            )

    return _h36m_32_to_canonical_17(x)


def _to_object_sequences(poses: np.ndarray) -> list[np.ndarray]:
    if poses.dtype == object:
        return [
            canonicalize_pose_sequence(np.asarray(seq, dtype=np.float32), context=f"poses[{i}]")
            for i, seq in enumerate(poses.tolist())
        ]
    if poses.ndim != 4:
        raise ValueError(f"Expected poses shape [N,T,J,C] or object array, got {poses.shape}")
    return [
        canonicalize_pose_sequence(np.asarray(poses[i], dtype=np.float32), context=f"poses[{i}]")
        for i in range(poses.shape[0])
    ]


def load_split_npz(data_root: str | Path, split: str) -> tuple[list[np.ndarray], np.ndarray]:
    split_path = Path(data_root).expanduser().resolve() / f"{split}.npz"
    if not split_path.exists():
        raise FileNotFoundError(f"Missing split file: {split_path}")
    data = np.load(split_path, allow_pickle=True)
    if "poses" not in data.files or "labels" not in data.files:
        raise KeyError(f"{split_path} must contain 'poses' and 'labels'.")
    poses = _to_object_sequences(data["poses"])
    labels = data["labels"].astype(np.int64)
    if len(poses) != len(labels):
        raise ValueError(f"{split_path}: len(poses) != len(labels)")
    return poses, labels


def _resample_to_length(pose: np.ndarray, target_len: int) -> np.ndarray:
    t, j, c = pose.shape
    if t == target_len:
        return pose
    if t <= 1:
        return np.repeat(pose, target_len, axis=0)
    src = np.linspace(0, t - 1, num=target_len)
    left = np.floor(src).astype(np.int64)
    right = np.clip(left + 1, 0, t - 1)
    alpha = (src - left)[:, None, None].astype(np.float32)
    return (1.0 - alpha) * pose[left] + alpha * pose[right]


def extract_temporal_window(
    pose: np.ndarray,
    seq_len: int,
    *,
    start: int | None = None,
    crop_mode: str = "center",
) -> tuple[np.ndarray, int]:
    """
    Contiguous ``seq_len`` frames at native sampling (no interpolation).

    If ``T >= seq_len`` and ``start`` is given, uses ``pose[start:start+seq_len]`` (clamped).
    If ``start`` is None and ``T >= seq_len``, uses ``crop_mode``: ``center`` or ``first``.
    If ``T < seq_len``, right-pads by repeating the last frame.
    Returns ``(chunk float32 [seq_len,J,3], start_index)``.
    """
    pose = np.asarray(pose, dtype=np.float32)
    if pose.ndim != 3 or pose.shape[2] != 3:
        raise ValueError(f"Expected pose [T, J, 3], got {pose.shape}")
    t = int(pose.shape[0])
    if t <= 0:
        raise ValueError("empty temporal dimension")
    sl = int(seq_len)
    if sl <= 0:
        raise ValueError("seq_len must be > 0")

    if t >= sl:
        if start is not None:
            st = max(0, min(int(start), t - sl))
        elif crop_mode == "first":
            st = 0
        elif crop_mode == "center":
            st = max(0, (t - sl) // 2)
        else:
            raise ValueError(f"Unknown crop_mode: {crop_mode}")
        chunk = pose[st : st + sl].copy()
    else:
        st = 0
        pad = np.repeat(pose[-1:], sl - t, axis=0)
        chunk = np.concatenate([pose, pad], axis=0)
    return chunk, st


def normalize_window(chunk: np.ndarray) -> np.ndarray:
    """Same per-window normalization as training datasets (mean/std over time and joints)."""
    chunk = np.asarray(chunk, dtype=np.float32)
    pose_mean = chunk.mean(axis=(0, 1), keepdims=True)
    pose_std = chunk.std(axis=(0, 1), keepdims=True) + 1e-6
    return ((chunk - pose_mean) / pose_std).astype(np.float32)


class MotionWindowDataset(Dataset):
    """
    Fixed-length **contiguous** windows from variable-length clips at native sampling (no FPS change).

    Each original sequence ``poses[i]`` with length ``T`` yields windows starting at
    ``0, stride, 2*stride, …`` while ``start + seq_len <= T``. Shorter clips use one window:
    ``pose`` is **right-padded** by repeating the last frame until ``seq_len``.

    The class label is the parent sequence label (all windows from one clip share the same class).
    Normalization matches :class:`MotionSplitDataset` (per-window mean/std over time and joints).
    """

    def __init__(
        self,
        poses: list[np.ndarray],
        labels: np.ndarray,
        seq_len: int,
        stride: int,
        normalize_windows: bool = True,
    ) -> None:
        self.poses = poses
        self.labels = labels.astype(np.int64)
        self.seq_len = int(seq_len)
        self.stride = max(1, int(stride))
        self.normalize_windows = bool(normalize_windows)
        if self.seq_len <= 0:
            raise ValueError("seq_len must be > 0")

        self._windows: list[tuple[int, int]] = []
        for si, pose in enumerate(poses):
            t = int(np.asarray(pose).shape[0])
            if t <= 0:
                continue
            if t >= self.seq_len:
                for start in range(0, t - self.seq_len + 1, self.stride):
                    self._windows.append((si, start))
            else:
                self._windows.append((si, 0))

    @property
    def windows(self) -> list[tuple[int, int]]:
        """``(sequence_index, start_frame)`` for each index in ``__getitem__``."""
        return self._windows

    def __len__(self) -> int:
        return len(self._windows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        si, start = self._windows[idx]
        pose = np.asarray(self.poses[si], dtype=np.float32)
        chunk, _ = extract_temporal_window(
            pose, self.seq_len, start=start, crop_mode="first"
        )
        if self.normalize_windows:
            chunk = normalize_window(chunk)
        return torch.from_numpy(chunk), torch.tensor(int(self.labels[si]), dtype=torch.long)


class MotionSplitDataset(Dataset):
    """Legacy: resamples each clip to fixed ``seq_len`` via linear interpolation in time."""

    def __init__(self, poses: list[np.ndarray], labels: np.ndarray, seq_len: int) -> None:
        self.poses = poses
        self.labels = labels
        self.seq_len = int(seq_len)
        if self.seq_len <= 0:
            raise ValueError("seq_len must be > 0")

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        pose = np.asarray(self.poses[idx], dtype=np.float32)
        pose = _resample_to_length(pose, self.seq_len)
        pose_mean = pose.mean(axis=(0, 1), keepdims=True)
        pose_std = pose.std(axis=(0, 1), keepdims=True) + 1e-6
        pose = (pose - pose_mean) / pose_std
        return torch.from_numpy(pose), torch.tensor(int(self.labels[idx]), dtype=torch.long)
