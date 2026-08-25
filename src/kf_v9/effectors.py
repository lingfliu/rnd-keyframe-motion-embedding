"""Distal effectors and their kinematics. Z is up (VideoPose3D millimetre xyz)."""

from __future__ import annotations

import numpy as np

R_FOOT, L_FOOT = 3, 6
R_KNEE, L_KNEE = 2, 5
L_HAND, R_HAND = 13, 16
HIP = 0
HEIGHT_AXIS = 2

LOWER = ("r_foot", "l_foot", "r_knee", "l_knee")
UPPER = ("l_hand", "r_hand")
ALL = LOWER + UPPER

INDEX: dict[str, int] = {
    "r_foot": R_FOOT,
    "l_foot": L_FOOT,
    "r_knee": R_KNEE,
    "l_knee": L_KNEE,
    "l_hand": L_HAND,
    "r_hand": R_HAND,
}
PART: dict[str, str] = {
    "r_foot": "lower",
    "l_foot": "lower",
    "r_knee": "lower",
    "l_knee": "lower",
    "l_hand": "upper",
    "r_hand": "upper",
}

ROLE_FREE = 0
ROLE_INTERACT = 1
ROLE_SUPPORT = 2


def as_xyz(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3 or x.shape[-1] != 3:
        raise ValueError(f"expected [T, J, 3], got {x.shape}")
    return x


def velocity(x: np.ndarray) -> np.ndarray:
    x = as_xyz(x)
    v = np.empty_like(x)
    if x.shape[0] == 0:
        return v
    v[0] = 0.0
    if x.shape[0] > 1:
        v[1:] = x[1:] - x[:-1]
        v[0] = v[1]
    return v


def acceleration(x: np.ndarray) -> np.ndarray:
    return velocity(velocity(x))


def joint_speed(x: np.ndarray, joint: int) -> np.ndarray:
    v = velocity(x)[:, int(joint), :]
    return np.sqrt(np.sum(v * v, axis=-1))


def joint_height(x: np.ndarray, joint: int) -> np.ndarray:
    return as_xyz(x)[:, int(joint), HEIGHT_AXIS]


def ground_height(x: np.ndarray, *, q: float = 8.0) -> float:
    """Robust floor from both feet (millimetres)."""
    x = as_xyz(x)
    feet = x[:, [R_FOOT, L_FOOT], HEIGHT_AXIS].reshape(-1)
    return float(np.percentile(feet, q))


def effector_table(x: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    """Per-named-effector height (mm) and speed (mm / frame)."""
    x = as_xyz(x)
    out: dict[str, dict[str, np.ndarray]] = {}
    for name, j in INDEX.items():
        out[name] = {
            "index": np.int64(j),
            "height": joint_height(x, j),
            "speed": joint_speed(x, j),
            "pos": x[:, j, :].copy(),
        }
    return out


def state_at(x: np.ndarray, t: int, joint: int) -> dict[str, np.ndarray]:
    """Pose / vel / acc of one joint at ``t`` (forward differences)."""
    x = as_xyz(x)
    t0 = int(np.clip(t, 0, x.shape[0] - 1))
    v = velocity(x)
    a = acceleration(x)
    return {"pos": x[t0, joint].copy(), "vel": v[t0, joint].copy(), "acc": a[t0, joint].copy()}


def extrapolate(pos: np.ndarray, vel: np.ndarray, acc: np.ndarray, dt: float) -> np.ndarray:
    d = float(dt)
    return np.asarray(pos, dtype=np.float64) + d * np.asarray(vel, dtype=np.float64) + 0.5 * d * d * np.asarray(
        acc, dtype=np.float64
    )
