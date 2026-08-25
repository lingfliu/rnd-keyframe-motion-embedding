"""Free-end-effector heading breaks. Small fidgets are not candidates."""

from __future__ import annotations

import numpy as np

from kf_v9.effectors import INDEX, ROLE_FREE, as_xyz, joint_speed


def heading_turn(pos: np.ndarray) -> np.ndarray:
    """``[T]`` turning angle in radians. Zeros at the first two frames."""
    p = np.asarray(pos, dtype=np.float64)
    t = int(p.shape[0])
    out = np.zeros(t, dtype=np.float64)
    if t < 3:
        return out
    v = p[1:] - p[:-1]
    n = np.linalg.norm(v, axis=-1)
    left, right = v[:-1], v[1:]
    denom = np.clip(n[:-1] * n[1:], 1e-8, None)
    cos = np.sum(left * right, axis=-1) / denom
    out[2:] = np.arccos(np.clip(cos, -1.0, 1.0))
    return out


def _smooth_pos(pos: np.ndarray) -> np.ndarray:
    p = np.asarray(pos, dtype=np.float64)
    if p.shape[0] < 3:
        return p
    out = p.copy()
    out[1:-1] = (p[:-2] + p[1:-1] + p[2:]) / 3.0
    return out


def free_inflections(
    x: np.ndarray,
    roles: np.ndarray,
    *,
    min_turn_deg: float = 40.0,
    min_speed: float = 16.0,
    min_gap: int = 8,
    min_path: float = 70.0,
    max_reversal_deg: float = 140.0,
    hands: tuple[str, ...] = ("l_hand", "r_hand"),
) -> list[dict[str, object]]:
    """Local maxima of heading change on free hands.

    Walking reversals are ~180° with a speed dip — those are dropped.
    A reach hook is a smaller turn on a path that still has length.
    """
    x = as_xyz(x)
    t = int(x.shape[0])
    names = ("l_hand", "r_hand")
    thresh = np.deg2rad(float(min_turn_deg))
    rev = np.deg2rad(float(max_reversal_deg))
    gap = max(int(min_gap), 1)
    events: list[dict[str, object]] = []
    for h, name in enumerate(names):
        if name not in hands:
            continue
        j = INDEX[name]
        pos = _smooth_pos(x[:, j, :])
        turn = heading_turn(pos)
        speed = joint_speed(x, j)
        free = roles[:, h] == ROLE_FREE if roles.shape[1] > h else np.ones(t, dtype=bool)
        peaks: list[int] = []
        for k in range(3, t - 2):
            if not free[k]:
                continue
            if turn[k] < thresh or speed[k] < float(min_speed) or speed[k - 1] < float(min_speed):
                continue
            if turn[k] > rev:
                continue
            path = float(np.sum(speed[k - 3 : k + 1]))
            if path < float(min_path):
                continue
            if turn[k] >= turn[k - 1] and turn[k] >= turn[k + 1]:
                peaks.append(k)
        keep: list[int] = []
        for k in sorted(peaks, key=lambda u: -float(turn[u])):
            if any(abs(k - u) < gap for u in keep):
                continue
            keep.append(k)
        for k in sorted(keep):
            events.append(
                {
                    "t": int(k),
                    "type": "driver_inflection",
                    "part": "upper",
                    "effectors": [name],
                    "score": float(turn[k]),
                }
            )
    events.sort(key=lambda e: int(e["t"]))
    return events
