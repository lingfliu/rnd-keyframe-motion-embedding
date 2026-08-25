"""Angle-domain pose relative to the first frame, plus padded v / a."""

from __future__ import annotations

import numpy as np

from kf_v10.skeleton import N_JOINTS, PARENT

EPS = 1e-8


def _rotvec_between_batch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotation vectors taking unit(a) to unit(b). ``a,b`` broadcast to [..., 3]."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na = np.linalg.norm(a, axis=-1, keepdims=True) + EPS
    nb = np.linalg.norm(b, axis=-1, keepdims=True) + EPS
    u = a / na
    v = b / nb
    c = np.cross(u, v)
    n = np.linalg.norm(c, axis=-1, keepdims=True)
    d = np.clip((u * v).sum(axis=-1, keepdims=True), -1.0, 1.0)
    axis = c / (n + EPS)
    ang = np.arctan2(n, d)
    out = axis * ang
    parallel = n.reshape(n.shape[:-1]) < EPS
    if np.any(parallel):
        anti = parallel & (d.reshape(d.shape[:-1]) < 0.0)
        if np.any(anti):
            fallback = np.zeros_like(u)
            fallback[..., 0] = 1.0
            use_y = np.abs(u[..., 0]) > 0.9
            fallback[use_y, 0] = 0.0
            fallback[use_y, 1] = 1.0
            axis2 = fallback - u * (fallback * u).sum(axis=-1, keepdims=True)
            axis2 = axis2 / (np.linalg.norm(axis2, axis=-1, keepdims=True) + EPS)
            out[anti] = (axis2 * np.pi)[anti]
        out[parallel & ~anti] = 0.0
    return out


def _rotvec_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return _rotvec_between_batch(np.asarray(a, dtype=np.float64).reshape(3), np.asarray(b, dtype=np.float64).reshape(3)).reshape(3)


def bone_dirs(xyz: np.ndarray) -> np.ndarray:
    """Outgoing parent→joint unit bones. Root is zeros. Shape [T, 17, 3]."""
    x = np.asarray(xyz, dtype=np.float64)
    out = np.zeros_like(x)
    for j in range(1, N_JOINTS):
        p = int(PARENT[j])
        b = x[:, j] - x[:, p]
        n = np.linalg.norm(b, axis=-1, keepdims=True) + EPS
        out[:, j] = b / n
    return out


def rotvecs_from_start(xyz: np.ndarray) -> np.ndarray:
    """Bone rotvec vs frame 0. Root channels are millimetre translation vs frame 0."""
    x = np.asarray(xyz, dtype=np.float64)
    t = int(x.shape[0])
    theta = np.zeros((t, N_JOINTS, 3), dtype=np.float64)
    if t == 0:
        return theta
    theta[:, 0] = x[:, 0] - x[0, 0]
    dirs = bone_dirs(x)
    u0 = dirs[0]
    for j in range(1, N_JOINTS):
        theta[:, j] = _rotvec_between_batch(np.broadcast_to(u0[j], dirs[:, j].shape), dirs[:, j])
    return theta


def bone_dirs(xyz: np.ndarray) -> np.ndarray:
    """Outgoing parent→joint unit bones. Root is zeros. Shape [T, 17, 3]."""
    x = np.asarray(xyz, dtype=np.float64)
    out = np.zeros_like(x)
    for j in range(1, N_JOINTS):
        p = int(PARENT[j])
        b = x[:, j] - x[:, p]
        n = np.linalg.norm(b, axis=-1, keepdims=True) + EPS
        out[:, j] = b / n
    return out


def rotvecs_from_start(xyz: np.ndarray) -> np.ndarray:
    """Bone rotvec vs frame 0. Root channels are millimetre translation vs frame 0."""
    x = np.asarray(xyz, dtype=np.float64)
    t = int(x.shape[0])
    theta = np.zeros((t, N_JOINTS, 3), dtype=np.float64)
    if t == 0:
        return theta
    theta[:, 0] = x[:, 0] - x[0, 0]
    dirs = bone_dirs(x)
    u0 = dirs[0]
    for j in range(1, N_JOINTS):
        for k in range(t):
            theta[k, j] = _rotvec_between(u0[j], dirs[k, j])
    return theta


def finite_diff(seq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """First and second differences. t=0: v=0,a=0. t=1: a=0."""
    y = np.asarray(seq, dtype=np.float64)
    t = int(y.shape[0])
    v = np.zeros_like(y)
    a = np.zeros_like(y)
    if t >= 2:
        v[1:] = y[1:] - y[:-1]
    if t >= 3:
        a[2:] = v[2:] - v[1:-1]
    return v, a


def kinematics_angle(xyz: np.ndarray) -> dict[str, np.ndarray]:
    """Cartesian clip [T,17,3] → angle pose / vel / acc, plus padded xyz vel/acc.

    Frame 0 is the start pose. Quantities that need 1–2 past frames are 0.
    """
    x = np.asarray(xyz, dtype=np.float64)
    theta = rotvecs_from_start(x)
    ang_vel, ang_acc = finite_diff(theta)
    xyz_vel, xyz_acc = finite_diff(x)
    return {
        "xyz": x,
        "theta": theta,
        "ang_vel": ang_vel,
        "ang_acc": ang_acc,
        "xyz_vel": xyz_vel,
        "xyz_acc": xyz_acc,
    }


def bone_angle_error(pred_xyz: np.ndarray, gt_xyz: np.ndarray) -> np.ndarray:
    """Per-frame mean geodesic bone error in degrees (joints 1..16)."""
    p = bone_dirs(pred_xyz)
    g = bone_dirs(gt_xyz)
    t = int(p.shape[0])
    err = np.zeros(t, dtype=np.float64)
    for k in range(t):
        acc = 0.0
        for j in range(1, N_JOINTS):
            rv = _rotvec_between(p[k, j], g[k, j])
            acc += float(np.linalg.norm(rv))
        err[k] = acc / float(N_JOINTS - 1)
    return err * (180.0 / np.pi)


def duration_from_angle(
    ang_vel: np.ndarray,
    ang_acc: np.ndarray,
    *,
    d_min: float = 8.0,
    d_max: float = 40.0,
) -> float:
    """|v|/|a| when the hinge is slowing down; else d_max."""
    v = np.asarray(ang_vel, dtype=np.float64).reshape(-1)
    a = np.asarray(ang_acc, dtype=np.float64).reshape(-1)
    speed = float(np.linalg.norm(v))
    accn = float(np.linalg.norm(a))
    if speed < 1e-6:
        return float(d_min)
    if accn > 1e-6 and float(np.dot(v, a)) < 0.0:
        return float(np.clip(speed / accn, d_min, d_max))
    return float(d_max)
