"""Keyframe times = local maxima of relative causal-prediction surprise.

No event map, no interpolant, no residual-entropy loop. K is the number
of peaks that survive the relative threshold and NMS, not a codec budget.
"""

from __future__ import annotations

import numpy as np

from kf_v8.surprise import prediction_surprise


def _local_max_times(score: np.ndarray, eligible: np.ndarray) -> np.ndarray:
    s = np.asarray(score, dtype=np.float64).reshape(-1)
    ok = np.asarray(eligible, dtype=bool).reshape(-1)
    t = int(s.size)
    if t < 3:
        return np.zeros((0,), dtype=np.int64)
    left = s[1:-1] > s[:-2]
    right = s[1:-1] >= s[2:]
    peaks = left & right & ok[1:-1]
    times = np.nonzero(peaks)[0] + 1
    return times.astype(np.int64)


def _nms(times: np.ndarray, scores: np.ndarray, *, min_gap: int, k_max: int) -> np.ndarray:
    if times.size == 0:
        return times.astype(np.int64)
    order = np.argsort(-np.asarray(scores, dtype=np.float64))
    keep: list[int] = []
    gap = max(int(min_gap), 1)
    cap = max(int(k_max), 0)
    for i in order.tolist():
        t = int(times[i])
        if any(abs(t - u) < gap for u in keep):
            continue
        keep.append(t)
        if cap > 0 and len(keep) >= cap:
            break
    return np.asarray(sorted(keep), dtype=np.int64)


def _anchor_times(length: int, anchor_end: int) -> np.ndarray:
    """Frames ``0 .. anchor_end``: pose, then velocity, then acceleration."""
    t = int(length)
    last = min(max(int(anchor_end), -1), t - 1)
    if last < 0 or t <= 0:
        return np.zeros((0,), dtype=np.int64)
    return np.arange(last + 1, dtype=np.int64)


def extract_keys(
    x: np.ndarray,
    *,
    max_keys: int = 16,
    min_keys: int = 0,
    edge_left: int = 2,
    edge_right: int = 0,
    min_gap: int = 6,
    rel_thresh: float = 0.25,
    energy_smooth: int = 5,
    energy_floor: float = 16.0,
    raw_floor: float = 1.0,
    min_energy: float = 10.0,
    energy_tail: int = 8,
    recency: float = 24.0,
    anchor_end: int = 2,
    joint_weight: str = "hop_inv",
    eps: float = 1e-12,
) -> dict[str, object]:
    """Detect keys on ``x`` of shape ``[T, J, C]``.

    Frames ``0 .. anchor_end`` are always keys. Default ``anchor_end=2``:
    frame 0 is the starting pose, frame 1 carries velocity, frame 2
    carries acceleration. Without that opening, later differences have
    no initial reference.

    Extra keys are surprise peaks on ``[max(edge_left, anchor_end+1), T)``.
    If the last ``energy_tail`` frames are quieter than ``min_energy``,
    only the opening anchors remain.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3:
        raise ValueError(f"expected [T, J, C], got {x.shape}")
    t = int(x.shape[0])
    curves = prediction_surprise(
        x,
        joint_weight=joint_weight,
        energy_smooth=energy_smooth,
        energy_floor=energy_floor,
        eps=eps,
    )
    score = np.asarray(curves["relative"], dtype=np.float64)
    raw = np.asarray(curves["raw"], dtype=np.float64)
    energy = np.asarray(curves["energy"], dtype=np.float64)
    tail = float(energy[-min(max(int(energy_tail), 1), energy.size) :].mean()) if energy.size else 0.0
    quiet = tail < float(min_energy)
    anchors = _anchor_times(t, int(anchor_end))
    eligible = np.zeros(t, dtype=bool)
    left = max(int(edge_left), int(anchor_end) + 1, 2)
    right = max(int(edge_right), 0)
    if left < t - right:
        eligible[left : t - right] = True
    extra = np.zeros((0,), dtype=np.int64)
    extra_budget = max(int(max_keys) - int(anchors.size), 0)
    if not quiet and extra_budget > 0:
        peak_times = _local_max_times(score, eligible)
        if peak_times.size:
            peak_score = score[peak_times]
            peak_raw = raw[peak_times]
            finite = np.isfinite(peak_score) & np.isfinite(peak_raw)
            peak_times = peak_times[finite]
            peak_score = peak_score[finite]
            peak_raw = peak_raw[finite]
            keep = peak_raw >= float(raw_floor)
            if peak_score.size:
                ceiling = float(np.max(peak_score))
                keep = keep & (peak_score >= float(rel_thresh) * max(ceiling, float(eps)))
            peak_times = peak_times[keep]
            peak_score = peak_score[keep]
            if peak_times.size and float(recency) > 0:
                age = (t - 1) - peak_times.astype(np.float64)
                peak_score = peak_score * np.exp(-age / float(recency))
            extra = _nms(peak_times, peak_score, min_gap=min_gap, k_max=extra_budget)
    keys = np.unique(np.concatenate([anchors, extra]).astype(np.int64)) if extra.size else anchors
    need_min = max(int(min_keys) - int(keys.size), 0)
    if need_min > 0 and np.any(eligible) and not quiet:
        ranked = np.argsort(-np.where(eligible, score, -np.inf))
        chosen = list(keys.tolist())
        for idx in ranked.tolist():
            if need_min <= 0:
                break
            if idx in chosen:
                continue
            if any(abs(idx - u) < max(int(min_gap), 1) for u in chosen):
                continue
            if not eligible[idx]:
                continue
            if raw[idx] < float(raw_floor):
                continue
            chosen.append(int(idx))
            need_min -= 1
        keys = np.asarray(sorted(chosen), dtype=np.int64)
    return {
        "keys": keys,
        "n_keys": int(keys.size),
        "n_anchors": int(anchors.size),
        "n_extra": int(keys.size - anchors.size),
        "anchors": anchors,
        "score": score,
        "raw": raw,
        "energy": energy,
        "eligible": eligible,
        "quiet": bool(quiet),
        "tail_energy": tail,
        "joint_weight": str(joint_weight),
    }
