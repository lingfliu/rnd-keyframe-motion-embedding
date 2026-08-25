"""Per-joint bounded F: pin on C, const-v / const-ω impulse on D."""

from __future__ import annotations

import numpy as np

from kf_v10.skeleton import CHILDREN, FEET, HANDS, N_JOINTS, ROOT

CONTACT_LEAVES: frozenset[int] = frozenset(FEET + HANDS)


def kappa_integral(tau: np.ndarray, d: np.ndarray | float) -> np.ndarray:
    d = np.maximum(np.asarray(d, dtype=np.float64), 1e-6)
    t = np.maximum(np.asarray(tau, dtype=np.float64), 0.0)
    u = np.minimum(t, d)
    return u - (u * u) / d + (u * u * u) / (3.0 * d * d)


def _rodrigues(axis: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Rotate a 3-vector by angles ``theta`` [N] around unit ``axis`` [3]."""
    axis = np.asarray(axis, dtype=np.float64).reshape(3)
    th = np.asarray(theta, dtype=np.float64).reshape(-1)
    x, y, z = float(axis[0]), float(axis[1]), float(axis[2])
    k = np.array(
        [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]],
        dtype=np.float64,
    )
    k2 = k @ k
    s = np.sin(th)[:, None, None]
    c = (1.0 - np.cos(th))[:, None, None]
    eye = np.eye(3, dtype=np.float64)
    return eye + s * k + c * k2


def rotate_offset(offset: np.ndarray, omega: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """Apply const-ω rotation to a bone offset. Returns [N, 3]."""
    b = np.asarray(offset, dtype=np.float64).reshape(3)
    w = np.asarray(omega, dtype=np.float64).reshape(3)
    t = np.asarray(tau, dtype=np.float64).reshape(-1)
    speed = float(np.linalg.norm(w))
    if speed < 1e-8:
        return np.broadcast_to(b, (int(t.size), 3)).copy()
    axis = w / speed
    rot = _rodrigues(axis, speed * t)
    return rot @ b


def flight_time(
    pos: np.ndarray,
    vel: np.ndarray,
    floor: float,
    *,
    g: float = -63.0,
    d_min: float = 8.0,
    d_max: float = 40.0,
) -> float:
    """Frames until z hits floor under constant g. Clip to [d_min, d_max]."""
    z0 = float(pos[2])
    vz = float(vel[2])
    dz = z0 - float(floor)
    if dz <= 2.0 and vz <= 0.0:
        return float(d_min)
    a = 0.5 * float(g)
    disc = vz * vz - 4.0 * a * dz
    if disc < 0.0 or abs(a) < 1e-9:
        return float(d_max)
    t1 = (-vz - np.sqrt(disc)) / (2.0 * a)
    t2 = (-vz + np.sqrt(disc)) / (2.0 * a)
    cand = [t for t in (t1, t2) if t > 0.5]
    if not cand:
        return float(d_max)
    return float(np.clip(min(cand), d_min, d_max))


def stopping_time(
    vel: np.ndarray,
    acc: np.ndarray,
    *,
    d_min: float = 8.0,
    d_max: float = 40.0,
) -> float:
    v = np.asarray(vel, dtype=np.float64)
    a = np.asarray(acc, dtype=np.float64)
    speed = float(np.linalg.norm(v))
    accn = float(np.linalg.norm(a))
    if speed < 1e-6:
        return float(d_min)
    if accn > 1e-3 and float(np.dot(v, a)) < 0.0:
        return float(np.clip(speed / accn, d_min, d_max))
    return float(d_max)


def confident_brake(
    vel: np.ndarray,
    acc: np.ndarray,
    *,
    d_min: float,
    d_max: float,
    min_speed: float = 28.0,
    min_acc: float = 12.0,
) -> float | None:
    """|v|/|a| only when the joint is clearly coming to a stop.

    Walking bob and fidget make v·a flip sign; those are unidentifiable.
    """
    v = np.asarray(vel, dtype=np.float64)
    a = np.asarray(acc, dtype=np.float64)
    speed = float(np.linalg.norm(v))
    accn = float(np.linalg.norm(a))
    if speed < float(min_speed) or accn < float(min_acc):
        return None
    if float(np.dot(v, a)) >= 0.0:
        return None
    d = speed / accn
    if d < float(d_min) * 0.5 or d > float(d_max) * 1.25:
        return None
    return float(np.clip(d, d_min, d_max))


def estimate_d(
    j: int,
    pos: np.ndarray,
    vel: np.ndarray,
    acc: np.ndarray,
    is_c: bool,
    *,
    floor: float,
    d_min: float,
    d_max: float,
    g: float,
    omega: float = 0.0,
) -> tuple[float, bool]:
    """Return (d, confident). Confident closed-form is not a learning target."""
    del pos, floor, g, omega
    if is_c:
        return 0.0, True
    if int(j) == ROOT:
        return float(d_max), True
    br = confident_brake(vel, acc, d_min=d_min, d_max=d_max)
    if br is not None:
        return br, True
    return float(d_max), False


def probe_joints(c: np.ndarray, d_mask: np.ndarray) -> np.ndarray:
    """Immediate children of D used to score that hinge's const-ω F.

    Contact leaves stay out: a swing foot is a slave, not a reason to add a key.
    """
    probes = np.zeros(N_JOINTS, dtype=bool)
    d_mask = np.asarray(d_mask, dtype=bool)
    c = np.asarray(c, dtype=bool)
    for j in np.flatnonzero(d_mask).tolist():
        if j == ROOT:
            continue
        for ch in CHILDREN[j]:
            if c[ch] or ch in CONTACT_LEAVES:
                continue
            probes[ch] = True
    probes &= ~c
    probes &= ~d_mask
    return probes


def predict_active(
    pos0: np.ndarray,
    vel0: np.ndarray,
    acc0: np.ndarray,
    c: np.ndarray,
    d_mask: np.ndarray,
    d_len: np.ndarray,
    omega_vec: np.ndarray,
    *,
    floor: float,
    g: float,
    dt: np.ndarray,
) -> np.ndarray:
    """Predict C∪D (and D-child probes) for each dt. Shape [N, 17, 3]."""
    del acc0, g
    dt = np.asarray(dt, dtype=np.float64).reshape(-1)
    n = int(dt.size)
    pred = np.full((n, N_JOINTS, 3), np.nan, dtype=np.float64)
    c = np.asarray(c, dtype=bool)
    d_mask = np.asarray(d_mask, dtype=bool)
    if np.any(c):
        pred[:, c, :] = pos0[c][None, :, :]
    if np.any(d_mask):
        dj = np.flatnonzero(d_mask)
        hold = np.minimum(dt[:, None], np.maximum(d_len[dj][None, :], 1e-6))
        pred[:, dj, :] = pos0[dj][None, :, :] + hold[:, :, None] * vel0[dj][None, :, :]
        for j in dj.tolist():
            if j not in FEET:
                continue
            pred[:, j, 2] = np.maximum(pred[:, j, 2], float(floor))
        for j in dj.tolist():
            d_j = max(float(d_len[j]), 1e-6)
            tau = np.minimum(dt, d_j)
            p_j = pred[:, j, :]
            if not np.all(np.isfinite(p_j)):
                p_j = pos0[j][None, :] + tau[:, None] * vel0[j][None, :]
            for ch in CHILDREN[j]:
                if c[ch] or ch in CONTACT_LEAVES:
                    continue
                if d_mask[ch]:
                    continue
                if j == ROOT:
                    continue
                pred[:, ch, :] = p_j + rotate_offset(pos0[ch] - pos0[j], omega_vec[j, ch], tau)
    return pred
