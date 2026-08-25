"""Reconstruction from a set of time indices.

Window endpoints are interpolation *anchors*, not detected keys. They fix the
boundary of the residual so interior inflections carry the leftover entropy.

``piecewise_linear`` is the original interpolant. ``gaussian_process`` is a
noise-free GP posterior mean: the prior mean is the endpoint lerp, and an RBF
kernel is conditioned on the residual at ``keys ∪ {0, T-1}``. With only the
two endpoints observed, that residual is identically zero, so the GP reduces
to the same chord the linear detector starts from.
"""

from __future__ import annotations

import numpy as np


def _knots(keys: np.ndarray, t: int) -> np.ndarray:
    if t <= 0:
        return np.zeros((0,), dtype=np.int64)
    knots = np.concatenate(([0], np.asarray(keys, dtype=np.int64).reshape(-1), [t - 1]))
    return np.unique(np.clip(knots, 0, t - 1))


def endpoint_lerp(x: np.ndarray) -> np.ndarray:
    """Linear interpolant through frames ``0`` and ``T-1`` only."""
    x = np.asarray(x, dtype=np.float64)
    t = int(x.shape[0])
    if t <= 1:
        return x.copy()
    alpha = np.linspace(0.0, 1.0, t, dtype=np.float64)[:, None, None]
    return (1.0 - alpha) * x[0] + alpha * x[-1]


def piecewise_linear(x: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """Interpolate ``x`` ``[T, J, C]`` through ``keys`` plus frames ``0`` and ``T-1``."""
    x = np.asarray(x, dtype=np.float64)
    t = int(x.shape[0])
    if t == 0:
        return x.copy()
    knots = _knots(keys, t)
    x_hat = np.empty_like(x)
    if knots.size == 1:
        x_hat[:] = x[knots[0]]
        return x_hat
    for left, right in zip(knots[:-1], knots[1:]):
        span = int(right - left)
        if span <= 0:
            x_hat[left] = x[left]
            continue
        alpha = np.linspace(0.0, 1.0, span + 1, dtype=np.float64)[:, None, None]
        x_hat[left : right + 1] = (1.0 - alpha) * x[left] + alpha * x[right]
    return x_hat


def _rbf(a: np.ndarray, b: np.ndarray, lengthscale: float) -> np.ndarray:
    dt = np.asarray(a, dtype=np.float64)[:, None] - np.asarray(b, dtype=np.float64)[None, :]
    ell = max(float(lengthscale), 1.0e-6)
    return np.exp(-0.5 * (dt / ell) ** 2)


def _solve_spd(k: np.ndarray, y: np.ndarray, jitter: float) -> np.ndarray:
    n = int(k.shape[0])
    eye = np.eye(n, dtype=np.float64)
    ridge = max(float(jitter), 1.0e-12)
    rhs = np.asarray(y, dtype=np.float64)
    for _ in range(8):
        try:
            return np.linalg.solve(k + ridge * eye, rhs)
        except np.linalg.LinAlgError:
            ridge *= 10.0
    return np.linalg.lstsq(k + ridge * eye, rhs, rcond=None)[0]


def gaussian_process(
    x: np.ndarray,
    keys: np.ndarray,
    *,
    lengthscale: float = 12.0,
    jitter: float = 1.0e-6,
) -> np.ndarray:
    """Noise-free RBF GP interpolant through ``keys`` plus window endpoints.

    Prior mean is the endpoint lerp. Observations are the residuals of that
    mean at the knots. Posterior mean is independent of kernel amplitude
    under exact interpolation; ``jitter`` is only a Cholesky ridge.
    """
    x = np.asarray(x, dtype=np.float64)
    t = int(x.shape[0])
    if t == 0:
        return x.copy()
    mu = endpoint_lerp(x)
    knots = _knots(keys, t)
    if knots.size <= 1:
        out = np.empty_like(x)
        out[:] = x[knots[0]] if knots.size == 1 else mu
        return out
    times = np.arange(t, dtype=np.float64)
    knot_t = knots.astype(np.float64)
    y = (x[knots] - mu[knots]).reshape(knots.size, -1)
    if np.max(np.abs(y)) < 1.0e-15:
        return mu
    k_nn = _rbf(knot_t, knot_t, lengthscale)
    alpha = _solve_spd(k_nn, y, jitter)
    k_star = _rbf(times, knot_t, lengthscale)
    resid = (k_star @ alpha).reshape(x.shape)
    return mu + resid


def interpolate(
    x: np.ndarray,
    keys: np.ndarray,
    *,
    kind: str = "gp",
    lengthscale: float = 12.0,
    jitter: float = 1.0e-6,
) -> np.ndarray:
    name = str(kind).strip().lower()
    if name in ("linear", "lerp", "piecewise_linear"):
        return piecewise_linear(x, keys)
    if name in ("gp", "rbf", "gaussian_process"):
        return gaussian_process(x, keys, lengthscale=lengthscale, jitter=jitter)
    raise ValueError(f"unknown interpolant kind={kind!r}")
