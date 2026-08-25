"""Infer constraint / driver / slave roles at one frame.

Any of the 17 joints may be C, D, or S. Constraints are contact pins
(ground or a low seat), not merely slow joints. Drivers are the sparse
hinges that still explain motion after those pins. Slaves are the rest:
filled by the chain, never a reason to add a key.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from kf_v10.skeleton import (
    CHILDREN,
    FEET,
    HANDS,
    KNEES,
    N_JOINTS,
    NAMES,
    ROOT,
    SPINE,
)

# (foot, knee, hip) compact-17
LEGS: tuple[tuple[int, int, int], ...] = ((3, 2, 1), (6, 5, 4))
# (wrist, elbow, shoulder)
ARMS: tuple[tuple[int, int, int], ...] = ((13, 12, 11), (16, 15, 14))


def joint_speed(vel: np.ndarray, t: int) -> np.ndarray:
    return np.sqrt(np.sum(vel[int(t)] * vel[int(t)], axis=-1))


def outgoing_omega(x: np.ndarray, vel: np.ndarray, t: int) -> np.ndarray:
    """Angular rate (rad/frame) of each joint's outgoing bones."""
    t = int(t)
    w = np.zeros(N_JOINTS, dtype=np.float64)
    for j in range(N_JOINTS):
        kids = CHILDREN[j]
        if not kids:
            continue
        rates: list[float] = []
        for c in kids:
            b = x[t, c] - x[t, j]
            bdot = vel[t, c] - vel[t, j]
            b2 = float(np.dot(b, b)) + 1e-8
            rates.append(float(np.linalg.norm(np.cross(b, bdot)) / b2))
        w[j] = max(rates) if rates else 0.0
    return w


def omega_vectors(x: np.ndarray, vel: np.ndarray, t: int) -> np.ndarray:
    """Outgoing angular-velocity vectors. Shape [17, 17, 3], row = parent."""
    t = int(t)
    out = np.zeros((N_JOINTS, N_JOINTS, 3), dtype=np.float64)
    for j in range(N_JOINTS):
        for c in CHILDREN[j]:
            b = x[t, c] - x[t, j]
            bdot = vel[t, c] - vel[t, j]
            b2 = float(np.dot(b, b)) + 1e-8
            out[j, c] = np.cross(b, bdot) / b2
    return out


HAND_FLOOR_BAND = 220.0
HAND_SEAT_BELOW_HIP = 80.0
HAND_SEAT_MAX_Z = 380.0


def hand_contact_mode(pos: np.ndarray, j: int, floor: float) -> str | None:
    """'floor', 'seat', or None. Frame is compact-17 xyz [17, 3].

    Hands on the ground (large hip–hand drop) use a floor contact band.
    Hands on the lap/chair, including a crouched sit that is also near the
    floor, pin the offset from the root so torso sway is not a 3D weld.
    """
    p = np.asarray(pos, dtype=np.float64)
    if p.ndim == 3:
        raise ValueError("hand_contact_mode expects a single frame [17, 3]")
    z = float(p[int(j), 2])
    hip_z = float(p[ROOT, 2])
    drop = hip_z - z
    near_floor = z < float(floor) + HAND_FLOOR_BAND
    on_seat = (z < hip_z - HAND_SEAT_BELOW_HIP) and (z < float(floor) + HAND_SEAT_MAX_Z)
    if near_floor and drop >= 200.0:
        return "floor"
    if on_seat or (near_floor and drop < 200.0):
        return "seat"
    return None


def _hand_bearing(x: np.ndarray, t: int, j: int, floor: float) -> bool:
    """True if the hand is load-bearing on the floor or a low seat."""
    return hand_contact_mode(x[int(t)], j, floor) is not None


def _exclusive_stance_foot(
    x: np.ndarray,
    t: int,
    speed: np.ndarray,
    eligible: list[int],
    prev: np.ndarray | None,
    *,
    speed_margin: float = 8.0,
) -> int | None:
    """One planted foot in C. Double support does not pin both xy origins.

    Pin the slower / lower foot. Keep the previous stance while it is still
    eligible, unless the other is clearly slower (real weight shift). The
    unloaded or fidgeting foot is S, so its xy slip does not add a residual key.
    """
    if not eligible:
        return None
    if len(eligible) == 1:
        return int(eligible[0])
    ranked = sorted(eligible, key=lambda j: (float(speed[j]), float(x[t, j, 2])))
    best = int(ranked[0])
    prev_keep: int | None = None
    if prev is not None:
        still = [int(j) for j in FEET if bool(prev[int(j)]) and int(j) in eligible]
        if len(still) == 1:
            prev_keep = still[0]
        elif len(still) >= 2:
            prev_keep = min(still, key=lambda j: (float(speed[j]), float(x[t, j, 2])))
    if prev_keep is None or prev_keep == best:
        return best
    if float(speed[best]) + float(speed_margin) < float(speed[prev_keep]):
        return best
    return int(prev_keep)


def infer_roles(
    x: np.ndarray,
    vel: np.ndarray,
    t: int,
    *,
    floor: float,
    v_pin: float = 20.0,
    v_release: float = 34.0,
    omega_min: float = 0.018,
    max_drivers: int = 4,
    prev_c: np.ndarray | None = None,
    z_contact: float = 90.0,
) -> dict[str, Any]:
    """Boolean masks C, D, S at frame t. Hysteresis uses ``prev_c`` if given."""
    t = int(t)
    speed = joint_speed(vel, t)
    c = np.zeros(N_JOINTS, dtype=bool)
    prev = None if prev_c is None else np.asarray(prev_c, dtype=bool)

    for j in FEET:
        z = float(x[t, j, 2])
        airborne = z > float(floor) + float(z_contact)
        if airborne:
            c[j] = False
        elif prev is not None and prev[j]:
            c[j] = speed[j] < float(v_release) * 1.25
        else:
            c[j] = speed[j] < float(v_release)

    eligible = [int(j) for j in FEET if bool(c[j])]
    keep = _exclusive_stance_foot(x, t, speed, eligible, prev)
    for j in FEET:
        c[j] = keep is not None and int(j) == int(keep)

    for j in KNEES:
        z = float(x[t, j, 2])
        near = z <= float(floor) + float(z_contact) + 50.0
        if near and speed[j] < float(v_pin):
            c[j] = True
        elif prev is not None and prev[j] and near and speed[j] < float(v_release):
            c[j] = True

    for j in HANDS:
        bearing = _hand_bearing(x, t, j, floor)
        if not bearing:
            c[j] = False
            continue
        if speed[j] < float(v_pin):
            c[j] = True
        elif prev is not None and prev[j] and speed[j] < float(v_release):
            c[j] = True

    omega = outgoing_omega(x, vel, t)
    score = omega.copy()
    if not c[ROOT]:
        score[ROOT] = max(score[ROOT], float(speed[ROOT]) / 180.0)
    score = np.where(c, 0.0, score)

    planted = bool(np.any(c[list(FEET)]))
    seated = bool(np.any(c[list(HANDS)]) or np.any(c[list(KNEES)]))
    if planted:
        score[ROOT] = 0.0
        for foot, knee, hip in LEGS:
            score[foot] = 0.0
            score[knee] = 0.0
            score[hip] = 0.0
    elif seated:
        score[ROOT] = 0.0

    d = np.zeros(N_JOINTS, dtype=bool)
    n_d = 0
    gate = float(omega_min)
    if planted:
        gate = max(gate, 0.045)
    for j in np.argsort(-score):
        j = int(j)
        if score[j] < gate or c[j]:
            continue
        d[j] = True
        n_d += 1
        if n_d >= int(max_drivers):
            break

    if planted:
        d[ROOT] = False
        for foot, knee, hip in LEGS:
            d[foot] = False
            d[knee] = False
            d[hip] = False
    elif seated:
        d[ROOT] = False

    for foot, knee, hip in LEGS:
        if d[foot] and (d[knee] or d[hip]):
            d[foot] = False
        if d[knee] and d[hip]:
            d[knee] = False

    for wrist, elbow, sh in ARMS:
        if c[wrist]:
            d[wrist] = False
            d[elbow] = False
            d[sh] = False
        else:
            d[wrist] = False
            if d[elbow] and d[sh]:
                d[elbow] = False
            arm_min = 4.0 * float(omega_min)
            if planted or seated:
                arm_min = max(arm_min, 0.08)
            if score[sh] < arm_min:
                d[sh] = False
            if score[elbow] < arm_min:
                d[elbow] = False

    for j in SPINE:
        if d[j] and score[j] < 1.4 * float(omega_min):
            d[j] = False

    if int(np.sum(d)) > int(max_drivers):
        keep = np.argsort(-np.where(d, score, -1.0))[: int(max_drivers)]
        new_d = np.zeros_like(d)
        new_d[keep] = True
        d = new_d

    if not np.any(d) and np.any(~c) and not planted and not seated:
        j = int(np.argmax(np.where(c, -1.0, score)))
        if not c[j]:
            d[j] = True

    s = ~c & ~d
    return {
        "t": t,
        "C": c,
        "D": d,
        "S": s,
        "speed": speed,
        "omega": omega,
        "n_c": int(np.sum(c)),
        "n_d": int(np.sum(d)),
        "joints_c": [NAMES[i] for i in np.flatnonzero(c).tolist()],
        "joints_d": [NAMES[i] for i in np.flatnonzero(d).tolist()],
    }


def stance_foot(c: np.ndarray) -> int | None:
    """Exclusive planted foot, or None if airborne. At most one foot is C."""
    planted = [int(j) for j in FEET if bool(c[int(j)])]
    if len(planted) == 1:
        return planted[0]
    return None


def roles_changed(
    a: dict[str, Any],
    b: dict[str, Any],
    *,
    residual: float | None = None,
    eps: float = 80.0,
) -> bool:
    """Role key: stance-foot identity, leftover contact, or leaving the ground.

    Relabeling D is not a key. A fidgeting second foot is S, not a stance change.
    """
    del residual, eps
    ca = np.asarray(a["C"], dtype=bool)
    cb = np.asarray(b["C"], dtype=bool)
    sa, sb = stance_foot(ca), stance_foot(cb)
    if sa is not None and sb is not None and sa != sb:
        return True
    other_a = ca.copy()
    other_b = cb.copy()
    other_a[list(FEET)] = False
    other_b[list(FEET)] = False
    if np.any(other_a != other_b):
        return True
    on_a = bool(np.any(ca[list(FEET)]))
    on_b = bool(np.any(cb[list(FEET)]))
    return on_a != on_b
