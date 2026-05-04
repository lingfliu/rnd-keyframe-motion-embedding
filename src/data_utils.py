from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def _to_object_sequences(poses: np.ndarray) -> list[np.ndarray]:
    if poses.dtype == object:
        return [np.asarray(seq, dtype=np.float32) for seq in poses.tolist()]
    if poses.ndim != 4:
        raise ValueError(f"Expected poses shape [N,T,J,C] or object array, got {poses.shape}")
    return [np.asarray(poses[i], dtype=np.float32) for i in range(poses.shape[0])]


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


class MotionSplitDataset(Dataset):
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
