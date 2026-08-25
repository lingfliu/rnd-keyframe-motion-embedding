"""Backward residual on constraint and driver joints only."""

from __future__ import annotations

from typing import Any

import numpy as np

from kf_v10.drive import CONTACT_LEAVES, estimate_d, predict_active, probe_joints, rotate_offset
from kf_v10.roles import HAND_FLOOR_BAND, hand_contact_mode, infer_roles, omega_vectors
from kf_v10.skeleton import CHILDREN, FEET, HANDS, KNEES, ROOT
from kf_v9.effectors import as_xyz, velocity

N_JOINTS = 17


def kinematics(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = as_xyz(x)
    v = velocity(x)
    a = velocity(v)
    return x, v, a


def snapshot(
    x: np.ndarray,
    vel: np.ndarray,
    acc: np.ndarray,
    t: int,
    *,
    floor: float,
    v_pin: float,
    v_release: float,
    omega_min: float,
    max_drivers: int,
    d_min: float,
    d_max: float,
    g: float,
    prev_c: np.ndarray | None = None,
    encoder: object | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    roles = infer_roles(
        x,
        vel,
        t,
        floor=floor,
        v_pin=v_pin,
        v_release=v_release,
        omega_min=omega_min,
        max_drivers=max_drivers,
        prev_c=prev_c,
    )
    t = int(t)
    w_vec = omega_vectors(x, vel, t)
    d_len = np.zeros(N_JOINTS, dtype=np.float64)
    confident = np.zeros(N_JOINTS, dtype=bool)
    learn = np.zeros(N_JOINTS, dtype=bool)
    for j in np.flatnonzero(roles["D"]).tolist():
        d_j, conf = estimate_d(
            j,
            x[t, j],
            vel[t, j],
            acc[t, j],
            is_c=False,
            floor=floor,
            d_min=d_min,
            d_max=d_max,
            g=g,
            omega=float(roles["omega"][j]),
        )
        d_len[j] = d_j
        confident[j] = bool(conf)
        learn[j] = not bool(conf)
    if encoder is not None and np.any(learn):
        from kf_v10.encode import feature_vector, predict_d

        feat = feature_vector(x, vel, t, roles["C"], roles["D"], roles["omega"])
        pred = predict_d(encoder, feat, d_min=d_min, d_max=d_max, device=device)
        for j in np.flatnonzero(learn).tolist():
            d_len[j] = float(pred[j])
    probes = probe_joints(roles["C"], roles["D"])
    return {
        **roles,
        "pos": x[t].copy(),
        "vel": vel[t].copy(),
        "acc": acc[t].copy(),
        "d": d_len,
        "confident": confident,
        "learn": learn,
        "omega_vec": w_vec,
        "probes": probes,
        "floor": float(floor),
        "g": float(g),
    }


def residual_from(
    x: np.ndarray,
    state: dict[str, Any],
    *,
    t1: int | None = None,
    driver_scale: float = 0.4,
) -> np.ndarray:
    """Combined residual: max(C pin, driver_scale * D/probe). Shape [n]."""
    c_err, d_err = residual_parts(x, state, t1=t1)
    return np.maximum(c_err, float(driver_scale) * d_err)


def residual_parts(
    x: np.ndarray,
    state: dict[str, Any],
    *,
    t1: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pin error on C, impulse error on D and D-child probes."""
    t0 = int(state["t"])
    t_end = int(x.shape[0] if t1 is None else t1)
    n = t_end - t0 - 1
    if n <= 0:
        z = np.zeros((0,), dtype=np.float64)
        return z, z
    dt = np.arange(1, n + 1, dtype=np.float64)
    pred = predict_active(
        state["pos"],
        state["vel"],
        state["acc"],
        state["C"],
        state["D"],
        state["d"],
        state["omega_vec"],
        floor=state["floor"],
        g=state["g"],
        dt=dt,
    )
    actual = x[t0 + 1 : t0 + 1 + n]

    def _max_err(mask: np.ndarray) -> np.ndarray:
        if not np.any(mask):
            return np.zeros(n, dtype=np.float64)
        diff = actual[:, mask] - pred[:, mask]
        return np.sqrt(np.sum(diff * diff, axis=-1)).max(axis=-1)

    c_err = contact_pin_error(
        actual,
        state["pos"],
        np.asarray(state["C"], dtype=bool),
        floor=float(state["floor"]),
    )
    planted = bool(np.any(np.asarray(state["C"], dtype=bool)[list(FEET)]))
    seated = bool(
        np.any(np.asarray(state["C"], dtype=bool)[list(HANDS)])
        or np.any(np.asarray(state["C"], dtype=bool)[list(KNEES)])
    )
    if planted or seated:
        d_err = angular_bone_error(x, state, dt)
    else:
        probes = np.asarray(state.get("probes", np.zeros(N_JOINTS, dtype=bool)), dtype=bool)
        d_mask = np.asarray(state["D"], dtype=bool) | probes
        d_err = _max_err(d_mask)
    return c_err, d_err


def contact_pin_error(
    actual: np.ndarray,
    pos0: np.ndarray,
    c: np.ndarray,
    *,
    floor: float,
    z_contact: float = 90.0,
    slip: float = 80.0,
) -> np.ndarray:
    """Foot pins: leave the contact band or slide. Hands: floor band or hip offset.

    Ankle markers bob in Z while planted; that is not a broken constraint.
    If two feet are ever both C, xy uses min (support holds if any foot holds);
    z uses max (any leave-band is takeoff). Exclusive stance is the usual case.
    Near-floor hands match the foot contact band. Seated hands pin the offset
    from the root (current root, so COM drop is not a weld). Knees use a
    contact band, not a world 3D weld. Hand or knee support is not flight.
    """
    n = int(actual.shape[0])
    if not np.any(c):
        return np.zeros(n, dtype=np.float64)
    err = np.zeros(n, dtype=np.float64)
    band = float(floor) + float(z_contact)
    hand_band = float(floor) + HAND_FLOOR_BAND
    foot_z: list[np.ndarray] = []
    foot_xy: list[np.ndarray] = []
    for j in np.flatnonzero(c).tolist():
        if j in FEET:
            e_z = np.maximum(actual[:, j, 2] - band, 0.0)
            xy = np.sqrt(np.sum((actual[:, j, :2] - pos0[j, :2]) ** 2, axis=-1))
            e_xy = np.maximum(xy - float(slip), 0.0)
            foot_z.append(e_z)
            foot_xy.append(e_xy)
        elif j in HANDS:
            mode = hand_contact_mode(pos0, j, floor)
            if mode == "floor":
                e_z = np.maximum(actual[:, j, 2] - hand_band, 0.0)
                xy = np.sqrt(np.sum((actual[:, j, :2] - pos0[j, :2]) ** 2, axis=-1))
                e_xy = np.maximum(xy - float(slip), 0.0)
                e = np.maximum(e_z, e_xy)
            else:
                off0 = pos0[j] - pos0[ROOT]
                offt = actual[:, j] - actual[:, ROOT]
                rel = np.sqrt(np.sum((offt - off0) ** 2, axis=-1))
                e = np.maximum(rel - float(slip), 0.0)
            err = np.maximum(err, e)
        elif j in KNEES:
            knee_band = float(floor) + float(z_contact) + 50.0
            e_z = np.maximum(actual[:, j, 2] - knee_band, 0.0)
            xy = np.sqrt(np.sum((actual[:, j, :2] - pos0[j, :2]) ** 2, axis=-1))
            e_xy = np.maximum(xy - float(slip), 0.0)
            e = np.maximum(e_z, e_xy)
            err = np.maximum(err, e)
        else:
            dlt = actual[:, j] - pos0[j]
            e = np.sqrt(np.sum(dlt * dlt, axis=-1))
            err = np.maximum(err, e)
    if foot_z:
        e_z = np.max(np.stack(foot_z, axis=0), axis=0)
        stacked_xy = np.stack(foot_xy, axis=0)
        e_xy = np.min(stacked_xy, axis=0) if stacked_xy.shape[0] > 1 else stacked_xy[0]
        err = np.maximum(err, np.maximum(e_z, e_xy))
    return err


def angular_bone_error(
    x: np.ndarray,
    state: dict[str, Any],
    dt: np.ndarray,
) -> np.ndarray:
    """Translation-invariant const-ω residual on outgoing bones of D.

    World xyz of thorax/shoulder still contains COM sway; bone offsets do not.
    """
    n = int(dt.size)
    t0 = int(state["t"])
    d_mask = np.asarray(state["D"], dtype=bool)
    c = np.asarray(state["C"], dtype=bool)
    if not np.any(d_mask):
        return np.zeros(n, dtype=np.float64)
    actual = x[t0 + 1 : t0 + 1 + n]
    pos0 = state["pos"]
    w_vec = state["omega_vec"]
    d_len = state["d"]
    errs: list[np.ndarray] = []
    for j in np.flatnonzero(d_mask).tolist():
        if j == ROOT:
            continue
        tau = np.minimum(dt, max(float(d_len[j]), 1e-6))
        for ch in CHILDREN[j]:
            if c[ch] or ch in CONTACT_LEAVES:
                continue
            b_hat = rotate_offset(pos0[ch] - pos0[j], w_vec[j, ch], tau)
            b_gt = actual[:, ch] - actual[:, j]
            errs.append(np.sqrt(np.sum((b_gt - b_hat) ** 2, axis=-1)))
    if not errs:
        return np.zeros(n, dtype=np.float64)
    return np.max(np.stack(errs, axis=0), axis=0)


def impulse_hold(
    vel: np.ndarray,
    t0: int,
    j: int,
    *,
    d_min: float,
    d_max: float,
    persist: int = 3,
) -> float:
    """Frames until driver j stays slow. Not F_∞; speed-based hold time."""
    speed = np.sqrt(np.sum(vel[:, int(j)] * vel[:, int(j)], axis=-1))
    t0 = int(t0)
    s0 = float(speed[t0])
    if s0 < 8.0:
        return float(d_min)
    need = max(0.35 * s0, 8.0)
    run = 0
    last = min(int(speed.shape[0]), t0 + int(d_max) + int(persist) + 1)
    for t in range(t0 + 1, last):
        if float(speed[t]) < need:
            run += 1
            if run >= int(persist):
                return float(np.clip(t - persist + 1 - t0, d_min, d_max))
        else:
            run = 0
    return float(d_max)


def interval_errors(
    x: np.ndarray,
    vel: np.ndarray,
    acc: np.ndarray,
    t0: int,
    t1: int,
    *,
    floor: float,
    kwargs: dict[str, Any],
    driver_scale: float = 0.4,
    encoder: object | None = None,
    device: str = "cpu",
) -> np.ndarray:
    state = snapshot(
        x,
        vel,
        acc,
        t0,
        floor=floor,
        prev_c=None,
        encoder=encoder,
        device=device,
        **kwargs,
    )
    return residual_from(x, state, t1=t1, driver_scale=driver_scale)
