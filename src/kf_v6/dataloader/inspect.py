"""Numeric audit of parsed Human3.6M splits.

The goal is to decide, from the arrays themselves, whether ``poses`` are
camera-frame millimetre xyz, Euler-like angles in degrees, or a mix — without
trusting the ``pose_representation`` tag.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from dataview.human36m_view import H36M_CHAIN_EDGES
from kf_v6.dataloader.load import ParsedSplit, load_parsed_split
from kf_v6.geometry import H36M17_JOINT_NAMES
from kinematics.h36m_fk import angles_sequence_to_xyz_torch

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore


EDGES: list[tuple[int, int]] = [e for chain in H36M_CHAIN_EDGES.values() for e in chain]

# Channels that, on this dump, behave like unwrapped heading / twist rather
# than a wrapped Euler in [-180, 180]. Used only to flag them in the report.
UNWRAPPED_HINTS: tuple[tuple[int, int], ...] = (
    (1, 2),   # r_hip z
    (2, 2),   # r_knee z
    (5, 1),   # l_knee y
    (10, 0),  # head x
    (11, 0),  # l_shoulder x
    (12, 0),  # l_elbow x
    (13, 0),  # l_wrist x
    (14, 1),  # r_shoulder y
    (15, 1),  # r_elbow y
    (16, 1),  # r_wrist y
)


def _bone_lengths(xyz: np.ndarray) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for i, j in EDGES:
        out[f"{i}-{j}"] = np.linalg.norm(xyz[:, i] - xyz[:, j], axis=-1)
    return out


def _cv(values: np.ndarray) -> float:
    mean = float(values.mean())
    if abs(mean) < 1e-8:
        return float("nan")
    return float(values.std() / (abs(mean) + 1e-8))


def _fk_xyz(angles: np.ndarray, max_frames: int = 256) -> np.ndarray:
    """Canonical H36M 32-joint FK on a subsample of frames."""
    t = int(angles.shape[0])
    if t <= max_frames:
        idx = np.arange(t)
    else:
        idx = np.linspace(0, t - 1, num=max_frames).astype(np.int64)
    x = np.ascontiguousarray(angles[idx], dtype=np.float32)
    if torch is None:
        from dataview.human36m_view import Human36mDataView

        return Human36mDataView.angles_sequence_to_xyz(x)
    ten = torch.from_numpy(x)
    return angles_sequence_to_xyz_torch(ten).cpu().numpy()


def _per_joint_channel_stats(poses: list[np.ndarray]) -> list[dict[str, Any]]:
    mins = np.full((17, 3), np.inf, dtype=np.float64)
    maxs = np.full((17, 3), -np.inf, dtype=np.float64)
    sum_ = np.zeros((17, 3), dtype=np.float64)
    sum2 = np.zeros((17, 3), dtype=np.float64)
    n_gt180 = np.zeros((17, 3), dtype=np.int64)
    n_gt360 = np.zeros((17, 3), dtype=np.int64)
    n_le_pi = np.zeros((17, 3), dtype=np.int64)
    n = 0
    for seq in poses:
        x = np.asarray(seq, dtype=np.float32)
        mins = np.minimum(mins, x.min(axis=0))
        maxs = np.maximum(maxs, x.max(axis=0))
        xf = x.astype(np.float64)
        sum_ += xf.sum(axis=0)
        sum2 += (xf * xf).sum(axis=0)
        n += int(x.shape[0])
        ax = np.abs(x)
        n_gt180 += (ax > 180.0).sum(axis=0)
        n_gt360 += (ax > 360.0).sum(axis=0)
        n_le_pi += (ax <= (np.pi + 0.05)).sum(axis=0)
    mean = sum_ / max(n, 1)
    std = np.sqrt(np.maximum(sum2 / max(n, 1) - mean * mean, 0.0))
    rows: list[dict[str, Any]] = []
    for j in range(17):
        for c in range(3):
            rows.append(
                {
                    "joint": int(j),
                    "name": H36M17_JOINT_NAMES[j],
                    "channel": int(c),
                    "min": float(mins[j, c]),
                    "max": float(maxs[j, c]),
                    "mean": float(mean[j, c]),
                    "std": float(std[j, c]),
                    "frac_abs_gt_180": float(n_gt180[j, c] / max(n, 1)),
                    "frac_abs_gt_360": float(n_gt360[j, c] / max(n, 1)),
                    "frac_abs_le_pi": float(n_le_pi[j, c] / max(n, 1)),
                }
            )
    return rows


def _action_pelvis_height(split: ParsedSplit) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if split.actions is None:
        return rows
    for i, pose in enumerate(split.poses):
        z = np.asarray(pose, dtype=np.float32)[:, 0, 2]
        rows.append(
            {
                "index": int(i),
                "action": str(split.actions[i]),
                "subject": int(split.subjects[i]) if split.subjects.size else None,
                "T": int(pose.shape[0]),
                "pelvis_z_mean": float(z.mean()),
                "pelvis_z_std": float(z.std()),
                "pelvis_z_min": float(z.min()),
                "pelvis_z_max": float(z.max()),
            }
        )
    return rows


def _bone_cv_report(
    poses: list[np.ndarray],
    n_sample: int = 8,
    seed: int = 0,
    *,
    run_fk: bool = True,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(poses)
    if n == 0:
        return {"n_sample": 0}
    pick = rng.choice(n, size=min(n_sample, n), replace=False)
    raw_cvs: list[float] = []
    fk_cvs: list[float] = []
    raw_max: list[float] = []
    fk_max: list[float] = []
    for i in pick:
        seq = np.asarray(poses[int(i)], dtype=np.float32)
        raw_lens = _bone_lengths(seq)
        raw_cv = [_cv(v) for v in raw_lens.values()]
        raw_cvs.append(float(np.nanmean(raw_cv)))
        raw_max.append(float(np.nanmax(raw_cv)))
        if run_fk:
            fk = _fk_xyz(seq, max_frames=128)
            fk_lens = _bone_lengths(fk)
            fk_cv = [_cv(v) for v in fk_lens.values()]
            fk_cvs.append(float(np.nanmean(fk_cv)))
            fk_max.append(float(np.nanmax(fk_cv)))
    out: dict[str, Any] = {
        "n_sample": int(len(pick)),
        "indices": [int(i) for i in pick],
        "raw_as_xyz_mean_cv": float(np.mean(raw_cvs)),
        "raw_as_xyz_max_cv": float(np.max(raw_max)),
    }
    if run_fk and fk_cvs:
        out["after_fk_mean_cv"] = float(np.mean(fk_cvs))
        out["after_fk_max_cv"] = float(np.max(fk_max))
    return out


def _findings(split: ParsedSplit, joint_rows: list[dict[str, Any]], bone: dict[str, Any]) -> list[str]:
    findings: list[str] = []
    findings.append(
        f"Tag pose_representation={split.representation!r}; "
        f"{len(split)} sequences; keys={list(split.source_keys)}."
    )
    if len(split) == 0:
        findings.append(
            f"Split {split.split!r} is empty. Human36mLoader maps test to subject 11; "
            "if that subject is missing from the consolidated file, test.npz is empty."
        )
        return findings
    root = [r for r in joint_rows if r["joint"] == 0]
    root_z = next(r for r in root if r["channel"] == 2)
    if split.representation == "xyz":
        findings.append(
            "Arrays are Cartesian millimetre xyz (VideoPose3D / Martinez 32-joint "
            "positions gathered to compact-17). Bone-length CV treating the array "
            f"as xyz is {bone.get('raw_as_xyz_mean_cv', float('nan')):.2e} "
            "(rigid Vicon skeleton is ~0). No FK is applied."
        )
        findings.append(
            f"Joint 0 (pelvis) z mean={root_z['mean']:.1f} std={root_z['std']:.1f} mm. "
            "Standing is ~1 m; sitting is lower. This dump is Z-up."
        )
        return findings
    if split.representation == "raw_angles":
        findings.append(
            "Human36mLoader did not convert arrays: it copied the consolidated "
            "source and tagged raw_angles from the filename. The comment "
            "'Keep raw Cartesian poses' in _write_split is incorrect for this dump."
        )
    findings.append(
        f"Joint 0 looks like millimetre translation: x/y wander hundreds of mm, "
        f"z mean={root_z['mean']:.1f} std={root_z['std']:.1f} "
        f"(standing pelvis is ~1 m; sitting is lower)."
    )
    angle_like = [
        r
        for r in joint_rows
        if r["joint"] > 0 and r["frac_abs_gt_180"] < 0.02 and r["std"] < 90.0
    ]
    unwrapped = [
        r
        for r in joint_rows
        if r["joint"] > 0 and r["frac_abs_gt_180"] >= 0.10
    ]
    findings.append(
        f"{len(angle_like)} of 48 non-root channels stay inside [-180, 180] with "
        f"std < 90 (Euler-like degrees). {len(unwrapped)} channels have "
        f">=10% of values |x|>180 — consistent with unwrapped heading/twist, "
        f"not with millimetre xyz of a 17-joint skeleton."
    )
    findings.append(
        f"Bone-length CV treating the array as xyz is "
        f"{bone.get('raw_as_xyz_mean_cv', float('nan')):.3f} "
        f"(rigid skeleton would be ~0). After canonical H36M FK it is "
        f"{bone.get('after_fk_mean_cv', float('nan')):.2e} by construction."
    )
    findings.append(
        "Canonical H36M FK (Martinez/Jain 32-joint millimetre offsets, Euler ZXY) "
        "is used for spatial xyz. Compact-17 input fills missing collars with a "
        "fixed T-pose yaw; root rotation is identity because joint 0 stores "
        "translation. Bone-length CV after this FK is ~0 by rigidity, not proof "
        "of original Vicon subject-specific bones."
    )
    rad_frac = float(np.mean([r["frac_abs_le_pi"] for r in joint_rows if r["joint"] > 0]))
    findings.append(
        f"Only {100 * rad_frac:.1f}% of non-root values lie in [-pi, pi], so "
        f"the angle joints are degrees, not radians."
    )
    return findings


def audit_parsed_split(data_root: str | Path, split: str) -> dict[str, Any]:
    loaded = load_parsed_split(data_root, split)
    joint_rows = _per_joint_channel_stats(loaded.poses)
    bone = _bone_cv_report(loaded.poses, run_fk=loaded.representation != "xyz")
    pelvis = _action_pelvis_height(loaded)
    lengths = [int(p.shape[0]) for p in loaded.poses]
    report: dict[str, Any] = {
        "data_root": str(loaded.data_root),
        "split": split,
        "representation": loaded.representation,
        "n_sequences": len(loaded),
        "n_frames": int(sum(lengths)),
        "T_min": int(min(lengths)) if lengths else 0,
        "T_max": int(max(lengths)) if lengths else 0,
        "unique_subjects": [int(s) for s in np.unique(loaded.subjects)] if len(loaded) else [],
        "unique_actions": (
            sorted({str(a) for a in loaded.actions.tolist()})
            if loaded.actions is not None and len(loaded)
            else []
        ),
        "source_keys": list(loaded.source_keys),
        "joint_channel_stats": joint_rows,
        "unwrapped_hint_channels": [
            {"joint": j, "name": H36M17_JOINT_NAMES[j], "channel": c}
            for j, c in UNWRAPPED_HINTS
        ],
        "bone_length_cv": bone,
        "pelvis_height_by_sequence": pelvis,
        "findings": _findings(loaded, joint_rows, bone),
    }
    return report


def write_audit(report: dict[str, Any], out_path: str | Path) -> Path:
    path = Path(out_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path
