"""Playback: same role-aware F for v10 / even / random placements."""

from __future__ import annotations

from typing import Any

import numpy as np

from kf_v10.residual import interval_errors, kinematics
from kf_v9.effectors import ground_height

METHODS = ("v10", "even", "random")

SNAP_KEYS = (
    "v_pin",
    "v_release",
    "omega_min",
    "max_drivers",
    "d_min",
    "d_max",
    "g",
)


def sanitize(times: np.ndarray, length: int) -> np.ndarray:
    t = int(length)
    if t <= 0:
        return np.zeros((0,), dtype=np.int64)
    raw = np.unique(np.asarray(times, dtype=np.int64).reshape(-1))
    return raw[(raw >= 0) & (raw < t)]


def even_times(n: int, length: int) -> np.ndarray:
    t = int(length)
    k = min(max(int(n), 1), t)
    if t <= 0:
        return np.zeros((0,), dtype=np.int64)
    if k == 1:
        return np.asarray([0], dtype=np.int64)
    return np.unique(np.round(np.linspace(0, t - 1, k)).astype(np.int64))


def random_times(n: int, length: int, rng: np.random.Generator) -> np.ndarray:
    t = int(length)
    k = min(max(int(n), 1), t)
    if t <= 0:
        return np.zeros((0,), dtype=np.int64)
    if k >= t:
        return np.arange(t, dtype=np.int64)
    return np.sort(rng.choice(t, size=k, replace=False).astype(np.int64))


def _pairs(keys: np.ndarray, length: int) -> list[tuple[int, int]]:
    ks = sanitize(keys, length)
    if ks.size == 0:
        return []
    ends = np.append(ks[1:], np.int64(length))
    return [(int(a), int(b)) for a, b in zip(ks.tolist(), ends.tolist())]


def _mean(xs: list[float]) -> float | None:
    return float(np.mean(xs)) if xs else None


def _snap_kw(detect_kw: dict[str, Any]) -> dict[str, Any]:
    defaults = {
        "v_pin": 20.0,
        "v_release": 34.0,
        "omega_min": 0.018,
        "max_drivers": 4,
        "d_min": 8.0,
        "d_max": 40.0,
        "g": -63.0,
    }
    return {k: detect_kw.get(k, defaults[k]) for k in SNAP_KEYS}


def bounded_score(
    x: np.ndarray,
    keys: np.ndarray,
    *,
    detect_kw: dict[str, Any],
    encoder: object | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    x, vel, acc = kinematics(x)
    t = int(x.shape[0])
    floor = ground_height(x)
    kw = _snap_kw(detect_kw)
    scale = float(detect_kw.get("driver_scale", 0.4))
    errs: list[float] = []
    for t0, t1 in _pairs(keys, t):
        errs.extend(
            interval_errors(
                x,
                vel,
                acc,
                t0,
                t1,
                floor=floor,
                kwargs=kw,
                driver_scale=scale,
                encoder=encoder,
                device=device,
            ).tolist()
        )
    ks = sanitize(keys, t)
    return {
        "driver_residual": _mean(errs),
        "n_keys": int(ks.size),
        "n_intervals": int(len(_pairs(keys, t))),
    }


def evaluate_controls(
    x: np.ndarray,
    *,
    keys: np.ndarray,
    keys_lower: np.ndarray | None = None,
    keys_upper: np.ndarray | None = None,
    detect_kw: dict[str, Any] | None = None,
    anchor_end: int = 2,
    seed: int = 0,
    encoder: object | None = None,
    device: str = "cpu",
    **_ignored: object,
) -> dict[str, Any]:
    del keys_lower, keys_upper
    detect_kw = dict(detect_kw or {})
    t = int(np.asarray(x).shape[0])
    start = np.asarray([min(int(anchor_end), t - 1)], dtype=np.int64) if t else np.zeros((0,), dtype=np.int64)
    ks = np.unique(np.concatenate([start, sanitize(keys, t)]))
    n = int(ks.size)
    rng = np.random.default_rng(int(seed))
    return {
        "n_compare": n,
        "methods": {
            "v10": bounded_score(x, ks, detect_kw=detect_kw, encoder=encoder, device=device),
            "even": bounded_score(x, even_times(n, t), detect_kw=detect_kw, encoder=encoder, device=device),
            "random": bounded_score(
                x, random_times(n, t, rng), detect_kw=detect_kw, encoder=encoder, device=device
            ),
        },
    }
