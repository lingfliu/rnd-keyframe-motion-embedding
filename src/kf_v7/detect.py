"""Greedy iterative keyframe detection by residual entropy.

Start from the interpolant through the window ends. Each step absorbs the
eligible frame with the largest leftover surprise, rebuilds the interpolant,
and stops when sequence entropy has flattened.

Eligible frames are either every interior time (``pool=all``) or the frozen
kinematic event peaks (``pool=events``).
"""

from __future__ import annotations

import numpy as np

from kf_v7.entropy import frame_energy, frame_entropy, joint_weights, sequence_entropy
from kf_v7.events import event_peak_times
from kf_v7.interp import interpolate


def extract_keys(
    x: np.ndarray,
    *,
    max_keys: int = 16,
    min_keys: int = 0,
    rel_tol: float = 0.02,
    abs_tol: float = 1e-4,
    edge: int = 2,
    place_weight: float = 1.0,
    eps: float = 1e-12,
    interp: str = "gp",
    gp_lengthscale: float = 12.0,
    gp_jitter: float = 1.0e-6,
    pool: str = "events",
    joint_weight: str = "hop_inv",
    event_edge: int = 4,
    event_max_peaks: int = 12,
    event_min_gap: int = 8,
) -> dict[str, object]:
    """Return detected key indices and the entropy trajectory.

    ``x`` is ``[T, J, C]`` Cartesian poses. Window endpoints still anchor the
    interpolant and are never keys. With ``pool=events`` the only candidates
    are event-map peaks; ranking and the ΔH stop rule are the same as v7.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3:
        raise ValueError(f"expected [T, J, C], got {x.shape}")
    t, j, _ = x.shape
    weights = joint_weights(j, joint_weight)
    k_max = max(int(max_keys), 0)
    k_min = max(int(min_keys), 0)
    edge_n = max(int(edge), 0)
    pool_name = str(pool).strip().lower()

    peaks = event_peak_times(
        x, edge=event_edge, max_peaks=event_max_peaks, min_gap=event_min_gap
    )
    if pool_name in ("events", "peaks", "event"):
        eligible = np.zeros(t, dtype=bool)
        if peaks.size:
            eligible[np.clip(peaks, 0, max(t - 1, 0))] = True
    elif pool_name in ("all", "interior"):
        eligible = np.ones(t, dtype=bool)
    else:
        raise ValueError(f"unknown candidate pool={pool!r}")
    if t > 0:
        eligible[: min(edge_n, t)] = False
        eligible[max(t - edge_n, 0) :] = False

    keys: list[int] = []
    h_hist: list[float] = []
    mag_hist: list[float] = []
    place_hist: list[float] = []
    mpjpe_hist: list[float] = []
    pick_hist: list[int] = []
    score_init: np.ndarray | None = None

    def _hat(key_list: list[int]) -> np.ndarray:
        return interpolate(
            x,
            np.asarray(key_list, dtype=np.int64),
            kind=interp,
            lengthscale=gp_lengthscale,
            jitter=gp_jitter,
        )

    def _state() -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        x_hat = _hat(keys)
        energy = frame_energy(x - x_hat, weights, eps=eps)
        scores_all = frame_entropy(energy, eps=eps)
        scores = np.where(eligible, scores_all, -np.inf)
        seq = sequence_entropy(energy, place_weight=place_weight, eps=eps)
        return x_hat, scores, scores_all, seq

    _, scores, scores_all, seq = _state()
    score_init = scores_all.copy()
    h_hist.append(seq["H"])
    mag_hist.append(seq["H_mag"])
    place_hist.append(seq["H_place"])
    mpjpe_hist.append(seq["mpjpe"])
    h0 = float(seq["H"])

    for _ in range(k_max):
        if not np.any(np.isfinite(scores) & eligible):
            break
        pick = int(np.argmax(np.where(eligible, scores, -np.inf)))
        if not np.isfinite(scores[pick]):
            break
        trial = keys + [pick]
        x_hat = _hat(trial)
        energy = frame_energy(x - x_hat, weights, eps=eps)
        seq = sequence_entropy(energy, place_weight=place_weight, eps=eps)
        drop = h_hist[-1] - float(seq["H"])
        if len(keys) >= k_min and drop < max(float(abs_tol), float(rel_tol) * (abs(h0) + 1.0e-6)):
            break
        keys.append(pick)
        eligible[pick] = False
        pick_hist.append(pick)
        scores_all = frame_entropy(energy, eps=eps)
        scores = np.where(eligible, scores_all, -np.inf)
        h_hist.append(seq["H"])
        mag_hist.append(seq["H_mag"])
        place_hist.append(seq["H_place"])
        mpjpe_hist.append(seq["mpjpe"])

    x_hat = _hat(keys)
    return {
        "keys": np.asarray(sorted(keys), dtype=np.int64),
        "keys_order": np.asarray(pick_hist, dtype=np.int64),
        "event_peaks": np.asarray(peaks, dtype=np.int64),
        "H": np.asarray(h_hist, dtype=np.float64),
        "H_mag": np.asarray(mag_hist, dtype=np.float64),
        "H_place": np.asarray(place_hist, dtype=np.float64),
        "mpjpe": np.asarray(mpjpe_hist, dtype=np.float64),
        "score_init": score_init,
        "x_hat": x_hat,
        "n_keys": int(len(keys)),
        "n_iters": int(len(h_hist) - 1),
        "n_event_peaks": int(peaks.size),
        "interp": str(interp),
        "pool": pool_name,
        "joint_weight": str(joint_weight),
        "gp_lengthscale": float(gp_lengthscale),
        "gp_jitter": float(gp_jitter),
    }
