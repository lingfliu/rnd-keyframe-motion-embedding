"""Residual entropy gate: skip fidget, keep concentrated breaks."""

from __future__ import annotations

import numpy as np


def joint_entropy(joint_err: np.ndarray, *, eps: float = 1e-12) -> float:
    """Shannon entropy of a 17-vector of non-negative joint residuals."""
    e = np.asarray(joint_err, dtype=np.float64).reshape(-1)
    e = np.clip(e, 0.0, None) + float(eps)
    p = e / float(e.sum())
    return float(-np.sum(p * np.log(p)))


def concentrated(
    joint_err: np.ndarray,
    *,
    eps_mm: float,
    entropy_frac: float = 0.85,
    peak_frac: float = 0.5,
) -> bool:
    """True if the residual is a structured break, not spread-out noise.

    High entropy and no joint near ``eps_mm`` → fidget, reject.
    """
    e = np.asarray(joint_err, dtype=np.float64).reshape(-1)
    peak = float(np.max(e)) if e.size else 0.0
    if peak >= float(peak_frac) * float(eps_mm):
        return True
    n = max(int(e.size), 1)
    h = joint_entropy(e)
    h_max = float(np.log(n))
    if h_max <= 0:
        return True
    return h < float(entropy_frac) * h_max
