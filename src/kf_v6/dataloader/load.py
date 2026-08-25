"""Read Human3.6M split npz files the same way training does."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from data_utils import canonicalize_pose_sequence, load_split_npz
from dataloader.human36m import Human36mLoader


@dataclass
class ParsedSplit:
    """One train/val/test split after the same canonicalize step as training."""

    data_root: Path
    split: str
    representation: str
    poses: list[np.ndarray]
    labels: np.ndarray
    subjects: np.ndarray
    actions: np.ndarray | None
    source_keys: tuple[str, ...]

    def __len__(self) -> int:
        return len(self.poses)

    def sequence_meta(self, index: int) -> dict[str, Any]:
        idx = int(index)
        pose = self.poses[idx]
        meta: dict[str, Any] = {
            "index": idx,
            "split": self.split,
            "T": int(pose.shape[0]),
            "J": int(pose.shape[1]),
            "C": int(pose.shape[2]),
            "label": int(self.labels[idx]),
            "subject": int(self.subjects[idx]) if self.subjects.size else None,
            "action": None,
        }
        if self.actions is not None and idx < len(self.actions):
            meta["action"] = str(self.actions[idx])
        return meta


def detect_pose_representation(data_root: str | Path, split: str) -> str:
    split_path = Path(data_root).expanduser().resolve() / f"{split}.npz"
    data = np.load(split_path, allow_pickle=True)
    if "pose_representation" in data.files:
        arr = data["pose_representation"]
        if arr.size > 0:
            return str(arr.reshape(-1)[0])
    return "xyz"


def load_parsed_split(data_root: str | Path, split: str) -> ParsedSplit:
    """Load one split. Poses are ``float32 [T, 17, 3]`` after canonicalize."""
    root = Path(data_root).expanduser().resolve()
    split_path = root / f"{split}.npz"
    if not split_path.exists():
        raise FileNotFoundError(f"Missing split file: {split_path}")

    raw = np.load(split_path, allow_pickle=True)
    poses, labels = load_split_npz(root, split)
    subjects = (
        raw["subjects"].astype(np.int64)
        if "subjects" in raw.files
        else np.full(len(labels), -1, dtype=np.int64)
    )
    actions = raw["actions"] if "actions" in raw.files else None
    return ParsedSplit(
        data_root=root,
        split=split,
        representation=detect_pose_representation(root, split),
        poses=poses,
        labels=labels,
        subjects=subjects,
        actions=actions,
        source_keys=tuple(raw.files),
    )


def resplit_consolidated(
    src: str | Path,
    dst: str | Path,
) -> dict[str, Any]:
    """Re-run the original subject split. Does not convert angles to xyz.

    ``Human36mLoader`` copies the consolidated arrays into train/val/test npz
    files and tags ``pose_representation`` from the source filename
    (``raw_angles`` if that substring is present). The comment in
    ``_write_split`` about "raw Cartesian poses" is therefore misleading when
    the source is ``consolidated_raw_angles.npz``.
    """
    return Human36mLoader().load(src_dir=str(src), dst_dir=str(dst))


def peek_consolidated(src: str | Path) -> dict[str, Any]:
    """Inspect a consolidated source without writing splits."""
    loader = Human36mLoader()
    parsed = loader.parse(src)
    poses = parsed["poses"]
    n = int(len(poses))
    shapes: list[tuple[int, ...]] = []
    for i in range(min(n, 3)):
        shapes.append(tuple(np.asarray(poses[i]).shape))
    first = canonicalize_pose_sequence(np.asarray(poses[0])) if n else None
    return {
        "source_file": str(parsed["source_file"]),
        "n_sequences": n,
        "keys": sorted(parsed.keys()),
        "sample_shapes": shapes,
        "canonical_first_shape": None if first is None else tuple(first.shape),
        "n_subjects": int(len(np.unique(parsed["subjects"]))) if n else 0,
        "subject_ids": np.unique(parsed["subjects"]).tolist() if n else [],
        "filename_tag": (
            "raw_angles"
            if "raw_angles" in Path(parsed["source_file"]).name.lower()
            else "xyz"
        ),
    }
