"""Discrete keyframe extraction for evaluation / visualisation.

Slot reconstruction uses unique argmax times of the K attention maps.
Gate reconstruction reads local maxima of a 1-D score with duration-based NMS.
"""

from __future__ import annotations

import numpy as np


def extract_keyframes(
    score: np.ndarray,
    duration: np.ndarray | None = None,
    *,
    threshold: float = 0.35,
    suppress_scale: float = 0.5,
    min_gap: int = 1,
) -> np.ndarray:
    """Return integer frame indices of extracted keys, sorted in time.

    Args:
        score: ``[T]`` in ``(0, 1)``.
        duration: ``[T]`` or ``[T, J]`` temporal support in frames. If ``[T, J]``
            the joint mean is used. If omitted, suppression falls back to
            ``min_gap`` only.
        threshold: minimum score to be considered a peak.
        suppress_scale: multiplied by the mean duration of a pair of peaks to
            get their minimum allowed distance.
        min_gap: hard lower bound on peak spacing (frames).
    """
    s = np.asarray(score, dtype=np.float64).reshape(-1)
    t = int(s.shape[0])
    if t == 0:
        return np.zeros((0,), dtype=np.int64)

    if duration is None:
        d = np.ones(t, dtype=np.float64)
    else:
        dur = np.asarray(duration, dtype=np.float64)
        d = dur.mean(axis=-1) if dur.ndim == 2 else dur.reshape(-1)
        if d.shape[0] != t:
            raise ValueError(f"duration length {d.shape[0]} != score length {t}")

    candidates: list[int] = []
    for i in range(t):
        if s[i] < float(threshold):
            continue
        left = s[i - 1] if i > 0 else -np.inf
        right = s[i + 1] if i + 1 < t else -np.inf
        if s[i] + 1e-12 >= left and s[i] + 1e-12 >= right:
            candidates.append(i)

    candidates.sort(key=lambda i: float(s[i]), reverse=True)
    kept: list[int] = []
    for i in candidates:
        ok = True
        for j in kept:
            gap = abs(i - j)
            need = max(int(min_gap), int(round(float(suppress_scale) * 0.5 * (d[i] + d[j]))))
            if gap < max(need, 1):
                ok = False
                break
        if ok:
            kept.append(i)
    kept.sort()
    return np.asarray(kept, dtype=np.int64)


def extract_slot_keyframes(
    slot_attn: np.ndarray,
    usage: np.ndarray | None = None,
    *,
    use_thresh: float = 0.5,
) -> np.ndarray:
    """Argmax times of *used* slots, unique and sorted.

    ``slot_attn`` is ``[K, T]`` or ``[B, K, T]`` (first batch item).
    ``usage`` is ``[K]`` or ``[B, K]``. Idle slots (``usage < use_thresh``)
    are dropped. If ``usage`` is omitted every slot is kept.
    """
    a = np.asarray(slot_attn, dtype=np.float64)
    if a.ndim == 3:
        a = a[0]
    if a.ndim != 2:
        raise ValueError(f"slot_attn must be [K, T], got {a.shape}")
    peaks = a.argmax(axis=-1).astype(np.int64)
    if usage is not None:
        u = np.asarray(usage, dtype=np.float64).reshape(-1)
        if u.shape[0] != peaks.shape[0]:
            raise ValueError(f"usage length {u.shape[0]} != K={peaks.shape[0]}")
        peaks = peaks[u >= float(use_thresh)]
    return np.sort(np.unique(peaks))
