"""Score selected frames with the same local model the detector uses.

Every method (v9 / even / random) predicts the six drivers the same way:

- support or interacting:  p_hat(t) = p(t0)
- free hand:               p_hat(t) = p(t0) + v(t0) dt + 1/2 a(t0) dt^2

Mid-chain joints are not in that model, so they are not in the millimetre
score. Even and random only change *which* frames are t0, not the formula.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from kf_v9.effectors import (
    INDEX,
    ROLE_INTERACT,
    ROLE_SUPPORT,
    as_xyz,
    extrapolate,
)
from kf_v9.gate import snapshot

DRIVER_JOINTS = (2, 3, 5, 6, 13, 16)
METHODS = ("v9", "even", "random")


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
    """Each key predicts until the next key, last key predicts until the end."""
    ks = sanitize(keys, length)
    if ks.size == 0:
        return []
    ends = np.append(ks[1:], np.int64(length))
    return [(int(a), int(b)) for a, b in zip(ks.tolist(), ends.tolist())]


def _mean(xs: list[float]) -> float | None:
    return float(np.mean(xs)) if xs else None


def fk_score(
    x: np.ndarray,
    keys_lower: np.ndarray,
    keys_upper: np.ndarray,
    support: np.ndarray,
    roles: np.ndarray,
) -> dict[str, Any]:
    """Driver error under the detector's pin / ballistic rule."""
    x = as_xyz(x)
    t = int(x.shape[0])
    pin: list[float] = []
    free: list[float] = []
    for t0, t1 in _pairs(keys_lower, t):
        last = snapshot(x, t0, support[t0], roles[t0])
        for k in range(t0 + 1, t1):
            for name, st in last["feet"].items():
                if not st["support"]:
                    continue
                d = x[k, INDEX[name]] - st["pos"]
                pin.append(float(np.sqrt(np.sum(d * d))))
    for t0, t1 in _pairs(keys_upper, t):
        last = snapshot(x, t0, support[t0], roles[t0])
        for k in range(t0 + 1, t1):
            for name, st in last["hands"].items():
                j = INDEX[name]
                if st["role"] in (ROLE_SUPPORT, ROLE_INTERACT):
                    d = x[k, j] - st["pos"]
                    pin.append(float(np.sqrt(np.sum(d * d))))
                else:
                    pred = extrapolate(st["pos"], st["vel"], st["acc"], k - t0)
                    d = x[k, j] - pred
                    free.append(float(np.sqrt(np.sum(d * d))))
    both = pin + free
    low = sanitize(keys_lower, t)
    up = sanitize(keys_upper, t)
    return {
        "mpjpe_driver": _mean(both),
        "mpjpe_pin": _mean(pin),
        "mpjpe_free": _mean(free),
        "n_pin": int(len(pin)),
        "n_free": int(len(free)),
        "n_keys": int(np.unique(np.concatenate([low, up])).size) if low.size or up.size else 0,
        "n_keys_lower": int(low.size),
        "n_keys_upper": int(up.size),
    }


def evaluate_controls(
    x: np.ndarray,
    *,
    keys: np.ndarray,
    keys_lower: np.ndarray,
    keys_upper: np.ndarray,
    support: np.ndarray,
    roles: np.ndarray,
    n_events: int = 0,
    anchor_end: int = 2,
    seed: int = 0,
) -> dict[str, Any]:
    x = as_xyz(x)
    t = int(x.shape[0])
    start = np.asarray([min(int(anchor_end), t - 1)], dtype=np.int64) if t else np.zeros((0,), dtype=np.int64)
    low = np.unique(np.concatenate([start, sanitize(keys_lower, t)]))
    up = np.unique(np.concatenate([start, sanitize(keys_upper, t)]))
    rng = np.random.default_rng(int(seed))
    return {
        "n_compare": int(np.unique(np.concatenate([low, up])).size) if low.size or up.size else 0,
        "methods": {
            "v9": fk_score(x, low, up, support, roles),
            "even": fk_score(x, even_times(int(low.size), t), even_times(int(up.size), t), support, roles),
            "random": fk_score(
                x,
                random_times(int(low.size), t, rng),
                random_times(int(up.size), t, rng),
                support,
                roles,
            ),
        },
    }
