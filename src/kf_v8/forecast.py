"""Frozen suffix predictor that sees only selected prefix frames.

Everyone starts from the last prefix pose (the cut). Velocity is the
recency-weighted mean of consecutive-knot finite differences. No suffix
frame is used. The same rule is applied to detected keys and to every
same-K baseline.
"""

from __future__ import annotations

import numpy as np

from kf_v7.entropy import frame_energy, joint_weights, sequence_entropy
from kf_v8.surprise import motion_energy, tail_energy


def sanitize_times(times: np.ndarray, length: int) -> np.ndarray:
    t = int(length)
    if t <= 0:
        return np.zeros((0,), dtype=np.int64)
    raw = np.unique(np.asarray(times, dtype=np.int64).reshape(-1))
    return raw[(raw >= 0) & (raw < t)]


def even_times(k: int, length: int) -> np.ndarray:
    t = int(length)
    n = min(max(int(k), 0), t)
    if n <= 0 or t <= 0:
        return np.zeros((0,), dtype=np.int64)
    if n == 1:
        return np.asarray([t - 1], dtype=np.int64)
    return np.unique(np.round(np.linspace(0, t - 1, n)).astype(np.int64))


def random_times(k: int, length: int, rng: np.random.Generator) -> np.ndarray:
    t = int(length)
    n = min(max(int(k), 0), t)
    if n <= 0 or t <= 0:
        return np.zeros((0,), dtype=np.int64)
    if n == 1 or t == 1:
        return np.asarray([t - 1], dtype=np.int64)
    pool = np.arange(t - 1, dtype=np.int64)
    take = rng.choice(pool, size=n - 1, replace=False)
    return np.sort(np.append(take.astype(np.int64), np.int64(t - 1)))


def all_times(length: int) -> np.ndarray:
    t = int(length)
    if t <= 0:
        return np.zeros((0,), dtype=np.int64)
    return np.arange(t, dtype=np.int64)


def recency_velocity(
    x: np.ndarray,
    times: np.ndarray,
    *,
    t_now: int,
    lengthscale: float,
    energy: np.ndarray | None = None,
    min_energy: float = 0.0,
) -> np.ndarray:
    """Weighted mean of consecutive-knot velocities. Recent segments weigh more.

    A segment whose mean motion energy is below ``min_energy`` is skipped so
    a fidget-to-now span cannot invent a drift through a still pose.
    """
    x = np.asarray(x, dtype=np.float64)
    knots = sanitize_times(times, int(x.shape[0]))
    j, c = int(x.shape[1]), int(x.shape[2])
    if knots.size < 2:
        return np.zeros((j, c), dtype=np.float64)
    ell = max(float(lengthscale), 1e-6)
    e = None if energy is None else np.asarray(energy, dtype=np.float64).reshape(-1)
    acc = np.zeros((j, c), dtype=np.float64)
    w_sum = 0.0
    floor = float(min_energy)
    for i in range(int(knots.size) - 1):
        t0 = int(knots[i])
        t1 = int(knots[i + 1])
        dt = float(t1 - t0)
        if dt <= 0:
            continue
        if e is not None and floor > 0:
            sl = e[t0 + 1 : t1 + 1] if t1 + 1 > t0 + 1 else e[t0 : t1 + 1]
            if sl.size and float(sl.mean()) < floor:
                continue
        w = float(np.exp(-(float(t_now) - float(t1)) / ell))
        acc += w * (x[t1] - x[t0]) / dt
        w_sum += w
    if w_sum <= 0:
        return np.zeros((j, c), dtype=np.float64)
    return acc / w_sum


def forecast_suffix(
    x_prefix: np.ndarray,
    times: np.ndarray,
    n_future: int,
    *,
    lengthscale: float = 16.0,
    include_last: bool = True,
    min_energy: float = 10.0,
    energy_tail: int = 8,
    energy_smooth: int = 5,
    fade_energy: float = 120.0,
    fade_tau: float = 8.0,
    joint_weight: str = "hop_inv",
) -> np.ndarray:
    """Predict ``n_future`` frames after the prefix from the selected times.

    The current pose is always the last prefix frame. ``include_last``
    adds that frame to the knot set so a lookback key can set velocity
    without being the only state. If the last ``energy_tail`` frames are
    quieter than ``min_energy``, velocity is zero: hold the cut pose.
    The same gate is applied to every method that calls this function.

    Mid-energy prefixes (gestures) fade the velocity: displacement saturates
    at about ``fade_tau`` frames. Prefixes louder than ``fade_energy`` keep
    constant velocity, which is what walking actually does.
    """
    x = np.asarray(x_prefix, dtype=np.float64)
    if x.ndim != 3:
        raise ValueError(f"expected [T, J, C], got {x.shape}")
    n = max(int(n_future), 0)
    out = np.empty((n, x.shape[1], x.shape[2]), dtype=np.float64)
    if n == 0:
        return out
    t_pre = int(x.shape[0])
    knots = sanitize_times(times, t_pre)
    if include_last and t_pre > 0:
        last = np.int64(t_pre - 1)
        if last not in knots:
            knots = np.sort(np.append(knots, last))
    origin = x[-1] if t_pre > 0 else np.zeros((x.shape[1], x.shape[2]), dtype=np.float64)
    weights = joint_weights(int(x.shape[1]), joint_weight)
    energy = motion_energy(x, weights, smooth=energy_smooth)
    e_tail = tail_energy(energy, last_n=energy_tail)
    hold = e_tail < float(min_energy)
    if hold:
        vel = np.zeros((x.shape[1], x.shape[2]), dtype=np.float64)
        steps = np.arange(1, n + 1, dtype=np.float64)
    else:
        vel = recency_velocity(
            x,
            knots,
            t_now=max(t_pre - 1, 0),
            lengthscale=lengthscale,
            energy=energy,
            min_energy=min_energy,
        )
        raw_steps = np.arange(1, n + 1, dtype=np.float64)
        if float(fade_energy) > 0 and e_tail < float(fade_energy):
            tau = max(float(fade_tau), 1e-6)
            steps = tau * (1.0 - np.exp(-raw_steps / tau))
        else:
            steps = raw_steps
    out[:] = origin.reshape(1, x.shape[1], x.shape[2]) + steps.reshape(n, 1, 1) * vel.reshape(
        1, x.shape[1], x.shape[2]
    )
    return out


def suffix_errors(
    pred: np.ndarray,
    truth: np.ndarray,
    *,
    joint_weight: str = "hop_inv",
    horizons: tuple[int, ...] = (8, 32),
) -> dict[str, float]:
    """Weighted MPJPE (v7 definition) and unweighted millimetre MPJPE."""
    pred = np.asarray(pred, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    if pred.shape != truth.shape:
        raise ValueError(f"shape mismatch {pred.shape} vs {truth.shape}")
    n = int(pred.shape[0])
    weights = joint_weights(int(pred.shape[1]), joint_weight)
    energy = frame_energy(pred - truth, weights)
    unweighted = np.sqrt(np.sum((pred - truth) ** 2, axis=-1)).mean(axis=-1)
    out: dict[str, float] = {
        "mpjpe_weighted": float(sequence_entropy(energy)["mpjpe"]) if n else 0.0,
        "mpjpe_mm": float(unweighted.mean()) if n else 0.0,
    }
    for h in horizons:
        hh = min(max(int(h), 0), n)
        if hh <= 0:
            out[f"mpjpe_weighted_h{int(h)}"] = 0.0
            out[f"mpjpe_mm_h{int(h)}"] = 0.0
            continue
        out[f"mpjpe_weighted_h{int(h)}"] = float(sequence_entropy(energy[:hh])["mpjpe"])
        out[f"mpjpe_mm_h{int(h)}"] = float(unweighted[:hh].mean())
    return out
