"""Import VideoPose3D / HyperDiff ``data_3d_h36m.npz`` into this repo's split format.

The archive is already forward-kinematics xyz (Martinez ``h36m.zip`` /
VideoPose3D ``positions_3d``): 32 joints, metres, Z-up, subject-specific
bone lengths. This module gathers the compact-17 skeleton, converts to
millimetres, and writes ``train/val/test.npz`` tagged ``pose_representation=xyz``.
No FK is applied.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from data_utils import H36M_32_TO_17_INDICES


SPLIT_SUBJECTS: dict[str, tuple[int, ...]] = {
    "train": (1, 5, 6, 7, 8),
    "val": (9,),
    "test": (11,),
}

# VideoPose3D keeps a few H36M filename aliases.
_ACTION_ALIASES: dict[str, str] = {
    "WalkDog": "WalkingDog",
    "Photo": "TakingPhoto",
}

_IDX17 = np.asarray(H36M_32_TO_17_INDICES, dtype=np.int64)


def _subject_int(key: str) -> int:
    text = str(key).strip().upper()
    if text.startswith("S") and text[1:].isdigit():
        return int(text[1:])
    return int(text)


def parse_action_name(raw: str) -> tuple[str, int]:
    """``'Walking 1'`` → ``('Walking', 1)``; ``'Directions'`` → ``('Directions', 0)``."""
    name = str(raw).strip()
    parts = name.rsplit(" ", 1)
    take = 0
    base = name
    if len(parts) == 2 and parts[1].isdigit():
        base, take = parts[0], int(parts[1])
    base = _ACTION_ALIASES.get(base, base)
    return base, take


def load_positions_3d(src: str | Path) -> dict[str, dict[str, np.ndarray]]:
    path = Path(src).expanduser().resolve()
    if path.is_dir():
        candidates = [
            path / "data_3d_h36m.npz",
            path / "data" / "data_3d_h36m.npz",
        ]
        for c in candidates:
            if c.exists():
                path = c
                break
        else:
            raise FileNotFoundError(
                f"No data_3d_h36m.npz under {src}. Checked {[str(c) for c in candidates]}"
            )
    data = np.load(path, allow_pickle=True)
    if "positions_3d" not in data.files:
        raise KeyError(f"{path} has keys {data.files}; expected 'positions_3d' (VideoPose3D).")
    obj = data["positions_3d"]
    table = obj.item() if getattr(obj, "shape", None) == () else obj
    if not isinstance(table, dict):
        raise TypeError(f"positions_3d must be a dict, got {type(table)}")
    return table


def _to_compact17_mm(xyz32: np.ndarray) -> np.ndarray:
    arr = np.asarray(xyz32, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"Expected [T, J, 3], got {arr.shape}")
    if int(arr.shape[1]) == 32:
        arr = np.ascontiguousarray(arr[:, _IDX17, :])
    elif int(arr.shape[1]) != 17:
        raise ValueError(f"Expected 32 or 17 joints, got J={arr.shape[1]}")
    peak = float(np.max(np.abs(arr)))
    # VideoPose3D stores metres (peak ~2). Official D3_Positions CDFs are millimetres.
    if peak < 20.0:
        arr = arr * 1000.0
    return np.ascontiguousarray(arr, dtype=np.float32)


def flatten_positions(
    table: dict[str, dict[str, np.ndarray]],
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, np.ndarray, list[str]]:
    rows: list[tuple[int, str, int, str, np.ndarray]] = []
    for subj_key, actions in table.items():
        subject = _subject_int(subj_key)
        if not isinstance(actions, dict):
            raise TypeError(f"subject {subj_key} is {type(actions)}, expected action dict")
        for raw_name, xyz in actions.items():
            canonical, take = parse_action_name(str(raw_name))
            pose = _to_compact17_mm(xyz)
            rows.append((subject, canonical, take, str(raw_name), pose))
    rows.sort(key=lambda r: (r[0], r[1], r[2], r[3]))

    names = sorted({r[1] for r in rows})
    name_to_label = {n: i for i, n in enumerate(names)}
    poses = [r[4] for r in rows]
    labels = np.asarray([name_to_label[r[1]] for r in rows], dtype=np.int64)
    subjects = np.asarray([r[0] for r in rows], dtype=np.int64)
    actions = np.asarray([r[1] for r in rows], dtype=object)
    source_names = [r[3] for r in rows]
    return poses, labels, subjects, actions, source_names


def write_xyz_splits(
    src: str | Path,
    dst: str | Path,
) -> dict[str, Any]:
    """Write train/val/test npz under ``dst``. Returns a summary dict."""
    src_path = Path(src).expanduser().resolve()
    dst_path = Path(dst).expanduser().resolve()
    dst_path.mkdir(parents=True, exist_ok=True)

    table = load_positions_3d(src_path)
    poses, labels, subjects, actions, source_names = flatten_positions(table)

    summary: dict[str, Any] = {
        "source": str(src_path),
        "output_dir": str(dst_path),
        "pose_representation": "xyz",
        "units": "millimetres",
        "up_axis": "Z",
        "n_total": int(len(poses)),
        "action_names": sorted({str(a) for a in actions.tolist()}),
        "subjects": sorted({int(s) for s in subjects.tolist()}),
        "splits": {},
    }

    for split, keep in SPLIT_SUBJECTS.items():
        mask = np.isin(subjects, list(keep))
        split_poses = np.empty(int(mask.sum()), dtype=object)
        idx = np.where(mask)[0]
        for k, i in enumerate(idx):
            split_poses[k] = poses[i]
        payload = {
            "poses": split_poses,
            "labels": labels[mask],
            "subjects": subjects[mask],
            "actions": actions[mask],
            "source_names": np.asarray([source_names[i] for i in idx], dtype=object),
            "pose_representation": np.array(["xyz"]),
        }
        out = dst_path / f"{split}.npz"
        np.savez_compressed(out, **payload)
        summary["splits"][split] = {
            "path": str(out),
            "n_sequences": int(mask.sum()),
            "n_frames": int(sum(int(poses[i].shape[0]) for i in idx)),
            "subjects": sorted(keep),
            "actions": sorted({str(actions[i]) for i in idx}),
        }
    return summary
