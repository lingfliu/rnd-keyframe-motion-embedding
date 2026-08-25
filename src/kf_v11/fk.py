"""Compose driver hinges: each driver FK-s its descendants; all pulses superpose."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np

from kf_v10.drive import _rodrigues
from kf_v10.skeleton import CHILDREN, DESCENDANTS, FEET, N_JOINTS, PARENT


def _hops() -> np.ndarray:
    hops = np.zeros(N_JOINTS, dtype=np.int64)
    for j in range(1, N_JOINTS):
        hops[j] = hops[int(PARENT[j])] + 1
    return hops


HOPS = _hops()


def extra_tau(t: int, t_last: int, t0: int, d: float) -> float:
    """Motion still to apply between two frames of the same pulse."""
    a = min(max(float(t) - float(t0), 0.0), float(d))
    b = min(max(float(t_last) - float(t0), 0.0), float(d))
    return max(a - b, 0.0)


def apply_hinge(pose: np.ndarray, joint: int, omega_row: np.ndarray, tau: float) -> np.ndarray:
    """Rotate descendants of ``joint`` by outgoing const-ω. Joint A is the hinge."""
    pose = np.asarray(pose, dtype=np.float64).copy()
    j = int(joint)
    if j == 0:
        return pose
    w = np.zeros(3, dtype=np.float64)
    for ch in CHILDREN[j]:
        w = w + np.asarray(omega_row[ch], dtype=np.float64)
    speed = float(np.linalg.norm(w))
    if speed < 1e-10 or float(tau) <= 0:
        return pose
    rot = _rodrigues(w / speed, np.asarray([speed * float(tau)]))[0]
    origin = pose[j].copy()
    for k in DESCENDANTS[j]:
        pose[k] = origin + rot @ (pose[k] - origin)
    return pose


def stance_joint(support: np.ndarray) -> int | None:
    planted = [int(j) for j in FEET if bool(support[int(j)])]
    if len(planted) == 1:
        return planted[0]
    return None


def roll_pose(
    pose: np.ndarray,
    drivers: Iterable[Any],
    t: int,
    t_ref: int,
    support: np.ndarray,
    pin: np.ndarray,
) -> np.ndarray:
    """FK-superpose unfinished drivers onto ``pose`` (the pose at ``t_ref``), then pin support.

    Each driver rotates its descendant chain. Pulses apply root-to-leaf so a
    proximal hinge moves a distal one. Leftover vs GT is the next-driver residual.
    """
    pose = np.asarray(pose, dtype=np.float64).copy()
    items = [dr for dr in drivers if dr.active(int(t)) or dr.active(int(t_ref))]
    items.sort(key=lambda dr: int(HOPS[int(dr.joint)]))
    for dr in items:
        tau = extra_tau(t, t_ref, dr.t0, dr.d)
        if int(dr.joint) == 0:
            vel = np.asarray(getattr(dr, "lin_vel", np.zeros(3)), dtype=np.float64).reshape(3)
            pose = pose + vel * float(tau)
            continue
        pose = apply_hinge(pose, dr.joint, dr.omega_row, tau)
    foot = stance_joint(support)
    if foot is not None:
        pose = pose + (np.asarray(pin, dtype=np.float64)[foot] - pose[foot])
    return pose
