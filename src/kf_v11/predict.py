"""1 s forecast from prefix keys and remaining per-joint durations."""

from __future__ import annotations

from typing import Any

import numpy as np

from kf_v10.skeleton import FEET, N_JOINTS
from kf_v11.detect import extract_keys
from kf_v11.fk import HOPS, apply_hinge, extra_tau
from kf_v11.reconstruct import score_xyz
from kf_v11.residual import Driver

HORIZON = 12  # ~1 s at 12.5 fps


def _omega_row(item: dict[str, Any]) -> np.ndarray:
    row = np.zeros((N_JOINTS, 3), dtype=np.float64)
    for ch in item.get("children") or []:
        row[int(ch["child"])] = np.asarray(ch["omega"], dtype=np.float64)
    return row


def _stance(support: np.ndarray) -> int | None:
    planted = [int(j) for j in FEET if bool(support[int(j)])]
    if len(planted) == 1:
        return planted[0]
    return None


def active_drivers_at(
    timeline: list[dict[str, Any]],
    t_now: int,
) -> tuple[np.ndarray, list[Driver]]:
    """Last roles at or before t_now, with pulses that still have remaining d."""
    support = np.zeros(N_JOINTS, dtype=bool)
    latest: dict[int, dict[str, Any]] = {}
    for ev in timeline:
        if int(ev["t"]) > int(t_now):
            break
        support = np.asarray(ev.get("support") or support, dtype=bool)
        for item in ev.get("drivers") or []:
            latest[int(item["joint"])] = item
    drivers: list[Driver] = []
    for item in latest.values():
        dr = Driver(
            joint=int(item["joint"]),
            t0=int(item["t0"]),
            d=float(item["d"]),
            pos=np.zeros((N_JOINTS, 3)),
            omega_row=_omega_row(item),
        )
        if dr.remaining(t_now) > 0:
            drivers.append(dr)
    return support, drivers


def forecast_from_cut(
    pose: np.ndarray,
    *,
    t_now: int,
    n_future: int,
    support: np.ndarray,
    drivers: list[Driver],
) -> np.ndarray:
    """Integrate remaining pulses from the observed cut pose. No suffix GT."""
    pose = np.asarray(pose, dtype=np.float64)
    n = max(int(n_future), 0)
    out = np.zeros((n, pose.shape[0], pose.shape[1]), dtype=np.float64)
    pin = pose.copy()
    foot = _stance(support)
    drivers = sorted(drivers, key=lambda dr: int(HOPS[dr.joint]))
    for i in range(n):
        t = int(t_now) + 1 + i
        pred = pose.copy()
        for dr in drivers:
            tau = extra_tau(t, int(t_now), dr.t0, dr.d)
            pred = apply_hinge(pred, dr.joint, dr.omega_row, tau)
        if foot is not None:
            pred = pred + (pin[foot] - pred[foot])
        out[i] = pred
    return out


def rollout_suffix(
    xyz: np.ndarray,
    *,
    prefix_len: int,
    horizon: int = HORIZON,
    extract_kw: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Detect on the prefix only, then F-roll at most ``horizon`` frames."""
    x = np.asarray(xyz, dtype=np.float64)
    t_pre = min(max(int(prefix_len), 1), int(x.shape[0]))
    n_fut = min(int(horizon), int(x.shape[0]) - t_pre)
    prefix = x[:t_pre]
    suffix = x[t_pre : t_pre + n_fut]
    detected = extract_keys(prefix, **(extract_kw or {}))
    t_now = t_pre - 1
    support, drivers = active_drivers_at(list(detected.get("timeline") or []), t_now)
    pred = forecast_from_cut(
        prefix[t_now],
        t_now=t_now,
        n_future=n_fut,
        support=support,
        drivers=drivers,
    )
    hold = np.repeat(prefix[t_now : t_now + 1], max(n_fut, 0), axis=0) if n_fut else np.zeros((0, 17, 3))
    out = {
        "n_keys": int(detected["n_keys"]),
        "n_future": n_fut,
        "n_active_drivers": int(len(drivers)),
        "pred": pred,
        "hold": hold,
        "suffix": suffix,
    }
    if n_fut > 0:
        out["v11"] = score_xyz(pred, suffix)
        out["last"] = score_xyz(hold, suffix)
    else:
        z = {"mpjpe_mm": 0.0, "mpjpe_mm_root": 0.0, "mpjpe_deg": 0.0}
        out["v11"] = z
        out["last"] = dict(z)
    return out
