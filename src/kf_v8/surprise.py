"""Causal one-step prediction surprise.

A frame is surprising when the pose that a constant-velocity rule would
have written from the past disagrees with what actually happened. The
score is that error divided by local motion energy, so a fast walk is
not automatically a string of keys.
"""

from __future__ import annotations

import numpy as np

from kf_v7.entropy import frame_energy, joint_weights


def constant_velocity_forecast(x: np.ndarray) -> np.ndarray:
    """``Xhat_t = 2 X_{t-1} - X_{t-2}``. Frames 0 and 1 copy the input."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3:
        raise ValueError(f"expected [T, J, C], got {x.shape}")
    hat = np.empty_like(x)
    hat[0] = x[0]
    if x.shape[0] == 1:
        return hat
    hat[1] = x[1]
    if x.shape[0] >= 3:
        hat[2:] = 2.0 * x[1:-1] - x[:-2]
    return hat


def motion_energy(
    x: np.ndarray,
    weights: np.ndarray,
    *,
    smooth: int = 5,
    eps: float = 1e-12,
) -> np.ndarray:
    """Per-frame joint-weighted squared speed, optionally box-smoothed."""
    x = np.asarray(x, dtype=np.float64)
    delta = np.zeros_like(x)
    if x.shape[0] > 1:
        delta[1:] = x[1:] - x[:-1]
    energy = frame_energy(delta, weights, eps=eps)
    width = max(int(smooth), 1)
    if width <= 1 or energy.size == 0:
        return energy
    if width % 2 == 0:
        width += 1
    kernel = np.ones(width, dtype=np.float64) / float(width)
    return np.convolve(energy, kernel, mode="same")


def tail_energy(energy: np.ndarray, *, last_n: int = 8) -> float:
    """Mean motion energy of the last ``last_n`` frames."""
    e = np.asarray(energy, dtype=np.float64).reshape(-1)
    n = min(max(int(last_n), 1), int(e.size))
    if n <= 0:
        return 0.0
    return float(e[-n:].mean())


def prediction_surprise(
    x: np.ndarray,
    *,
    joint_weight: str = "hop_inv",
    energy_smooth: int = 5,
    energy_floor: float = 16.0,
    eps: float = 1e-12,
) -> dict[str, np.ndarray]:
    """Return raw, relative, and energy curves for a Cartesian window.

    ``s_t`` is joint-weighted squared constant-velocity error.
    ``e_t`` is local motion energy. Relative surprise is
    ``s_t / (e_t + energy_floor)``. The floor stops a quiet fidget from
    becoming a huge score when ``e_t`` is near zero. Frames 0 and 1 have
    no two-step history; their scores are zero.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3:
        raise ValueError(f"expected [T, J, C], got {x.shape}")
    weights = joint_weights(int(x.shape[1]), joint_weight)
    hat = constant_velocity_forecast(x)
    raw = frame_energy(x - hat, weights, eps=eps)
    raw = raw.copy()
    raw[: min(2, raw.size)] = 0.0
    energy = motion_energy(x, weights, smooth=energy_smooth, eps=eps)
    relative = raw / (energy + max(float(energy_floor), float(eps)))
    relative[: min(2, relative.size)] = 0.0
    return {
        "raw": raw,
        "energy": energy,
        "relative": relative,
        "forecast": hat,
        "weights": weights,
        "tail_energy": tail_energy(energy, last_n=8),
    }
