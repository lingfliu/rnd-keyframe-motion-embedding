"""Rebuild a clip from support pins + superposed driver FK."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from kinematics.h36m_fk import spatial_mpjpe
from kf_v10.skeleton import N_JOINTS
from kf_v11.angles import bone_angle_error
from kf_v11.fk import roll_pose
from kf_v11.residual import Driver


def _omega_row_from_event(item: dict[str, Any]) -> np.ndarray:
    row = np.zeros((N_JOINTS, 3), dtype=np.float64)
    for ch in item.get("children") or []:
        row[int(ch["child"])] = np.asarray(ch["omega"], dtype=np.float64)
    return row


def reconstruct(
    xyz: np.ndarray,
    keys: np.ndarray,
    events: list[dict[str, Any]],
    *,
    floor: float = 0.0,
    timeline: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Copy GT at keys; between keys, FK-superpose unfinished drivers then pin support."""
    del floor
    x = np.asarray(xyz, dtype=np.float64)
    t_end = int(x.shape[0])
    out = np.zeros_like(x)
    if t_end == 0:
        return {"xyz": out, "driver_frames": np.zeros((0,), dtype=bool), "n_driver_frames": 0}
    key_set = {int(t) for t in np.asarray(keys, dtype=np.int64).tolist()}
    rows = list(timeline) if timeline else list(events)
    event_at = {int(e["t"]): e for e in rows}
    out[0] = x[0]
    last = x[0].copy()
    last_t = 0
    support = np.zeros(N_JOINTS, dtype=bool)
    pin = x[0].copy()
    drivers: dict[int, Driver] = {}
    driver_frames = np.zeros(t_end, dtype=bool)

    def _load_event(ev: dict[str, Any], t: int) -> None:
        nonlocal last, last_t, support, pin, drivers
        last = x[t].copy()
        last_t = int(t)
        support = np.asarray(ev.get("support") or np.zeros(N_JOINTS), dtype=bool)
        pin = x[t].copy()
        keep: dict[int, Driver] = {}
        for item in ev.get("drivers") or []:
            j = int(item["joint"])
            keep[j] = Driver(
                joint=j,
                t0=int(item["t0"]),
                d=float(item["d"]),
                pos=x[int(item["t0"])].copy() if 0 <= int(item["t0"]) < t_end else x[t].copy(),
                omega_row=_omega_row_from_event(item),
                lin_vel=np.zeros(3, dtype=np.float64),
            )
        drivers = keep

    if 0 in event_at:
        _load_event(event_at[0], 0)

    for t in range(t_end):
        if t in key_set:
            out[t] = x[t]
            if t in event_at:
                _load_event(event_at[t], t)
            else:
                last = x[t].copy()
                last_t = int(t)
                pin = x[t].copy()
            if any(dr.active(t) for dr in drivers.values()):
                driver_frames[t] = True
            continue
        if any(dr.active(t) for dr in drivers.values()):
            driver_frames[t] = True
        out[t] = roll_pose(last, drivers.values(), t, last_t, support, pin)
    return {
        "xyz": out,
        "driver_frames": driver_frames,
        "n_driver_frames": int(np.sum(driver_frames)),
    }


def hold_at_keys(xyz: np.ndarray, keys: np.ndarray) -> np.ndarray:
    x = np.asarray(xyz, dtype=np.float64)
    ks = np.unique(np.asarray(keys, dtype=np.int64))
    ks = ks[(ks >= 0) & (ks < x.shape[0])]
    out = np.zeros_like(x)
    if ks.size == 0:
        out[:] = x[:1]
        return out
    last = 0
    for t in range(int(x.shape[0])):
        if t in set(ks.tolist()):
            last = t
        out[t] = x[last]
    return out


def even_keys(n: int, length: int) -> np.ndarray:
    t = int(length)
    k = min(max(int(n), 1), t)
    if k <= 1:
        return np.asarray([0], dtype=np.int64)
    return np.unique(np.round(np.linspace(0, t - 1, k)).astype(np.int64))


def score_xyz(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    p = torch.from_numpy(np.asarray(pred, dtype=np.float32))
    g = torch.from_numpy(np.asarray(gt, dtype=np.float32))
    return {
        "mpjpe_mm": float(spatial_mpjpe(p, g, align="none").item()),
        "mpjpe_mm_root": float(spatial_mpjpe(p, g, align="root").item()),
        "mpjpe_deg": float(np.mean(bone_angle_error(pred, gt))),
    }
