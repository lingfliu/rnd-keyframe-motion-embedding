"""Independent kinematic proxies and same-K baselines for v7 audit.

These peaks are *not* the v6 event map and are not used by ``extract_keys``.
Foot height uses stored Z (VideoPose3D millimetre xyz, Z up).
"""

from __future__ import annotations

import numpy as np

from kf_v7.entropy import frame_energy, joint_weights, sequence_entropy
from kf_v7.interp import interpolate

R_FOOT = 3
L_FOOT = 6
FEET = (R_FOOT, L_FOOT)
END_EFFECTORS = (3, 6, 13, 16)
HEIGHT_AXIS = 2


def velocity(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    v = np.empty_like(x)
    v[0] = 0.0
    if x.shape[0] > 1:
        v[1:] = x[1:] - x[:-1]
        v[0] = v[1]
    return v


def foot_height(x: np.ndarray) -> np.ndarray:
    """``[T, 2]`` right/left foot Z in millimetres."""
    return np.asarray(x, dtype=np.float64)[:, list(FEET), HEIGHT_AXIS]


def foot_speed(x: np.ndarray) -> np.ndarray:
    """``[T, 2]`` right/left foot speed (mm / frame)."""
    v = velocity(x)[:, list(FEET), :]
    return np.sqrt(np.sum(v * v, axis=-1))


def ee_acc_mag(x: np.ndarray) -> np.ndarray:
    """``[T]`` mean end-effector acceleration magnitude."""
    a = velocity(velocity(x))
    j = int(x.shape[1])
    idx = [i for i in END_EFFECTORS if i < j]
    mag = np.sqrt(np.sum(a[:, idx, :] ** 2, axis=-1))
    return mag.mean(axis=-1)


def _nms_times(times: np.ndarray, scores: np.ndarray, *, min_gap: int, k_max: int | None) -> np.ndarray:
    if times.size == 0:
        return times.astype(np.int64)
    order = np.argsort(-np.asarray(scores, dtype=np.float64))
    keep: list[int] = []
    gap = max(int(min_gap), 1)
    for i in order.tolist():
        t = int(times[i])
        if any(abs(t - u) < gap for u in keep):
            continue
        keep.append(t)
        if k_max is not None and len(keep) >= int(k_max):
            break
    return np.asarray(sorted(keep), dtype=np.int64)


def local_extrema(
    signal: np.ndarray,
    *,
    mode: str,
    edge: int = 4,
    min_gap: int = 6,
    k_max: int | None = None,
    min_span: float = 0.0,
) -> np.ndarray:
    """Strict interior peaks or troughs, then score-greedy NMS."""
    s = np.asarray(signal, dtype=np.float64).reshape(-1)
    t = int(s.size)
    if t < 3:
        return np.zeros((0,), dtype=np.int64)
    if float(s.max() - s.min()) < float(min_span):
        return np.zeros((0,), dtype=np.int64)
    interior = np.zeros(t, dtype=bool)
    if mode == "min":
        interior[1:-1] = (s[1:-1] <= s[:-2]) & (s[1:-1] <= s[2:])
        score = -s
    elif mode == "max":
        interior[1:-1] = (s[1:-1] >= s[:-2]) & (s[1:-1] >= s[2:])
        score = s
    else:
        raise ValueError(f"mode must be min or max, got {mode!r}")
    e = max(int(edge), 0)
    if e > 0:
        interior[: min(e, t)] = False
        interior[max(t - e, 0) :] = False
    cand = np.flatnonzero(interior)
    return _nms_times(cand, score[cand], min_gap=min_gap, k_max=k_max)


def proxy_peaks(
    x: np.ndarray,
    *,
    edge: int = 4,
    foot_gap: int = 6,
    acc_gap: int = 8,
    speed_span_min: float = 20.0,
    height_span_min: float = 25.0,
    acc_span_min: float = 8.0,
) -> dict[str, np.ndarray]:
    """Three separate peak sets. Per-foot extrema are merged then NMS'd."""
    x = np.asarray(x, dtype=np.float64)
    h = foot_height(x)
    spd = foot_speed(x)
    height_times = np.unique(
        np.concatenate(
            [
                local_extrema(
                    h[:, 0], mode="min", edge=edge, min_gap=1, k_max=None, min_span=height_span_min
                ),
                local_extrema(
                    h[:, 1], mode="min", edge=edge, min_gap=1, k_max=None, min_span=height_span_min
                ),
            ]
        )
    )
    speed_times = np.unique(
        np.concatenate(
            [
                local_extrema(
                    spd[:, 0], mode="min", edge=edge, min_gap=1, k_max=None, min_span=speed_span_min
                ),
                local_extrema(
                    spd[:, 1], mode="min", edge=edge, min_gap=1, k_max=None, min_span=speed_span_min
                ),
            ]
        )
    )
    mean_spd = spd.mean(axis=1)
    height_score = -h.min(axis=1)
    return {
        "foot_speed_min": _nms_times(speed_times, -mean_spd[speed_times], min_gap=foot_gap, k_max=None),
        "foot_height_min": _nms_times(
            height_times, height_score[height_times], min_gap=foot_gap, k_max=None
        ),
        "ee_acc_max": local_extrema(
            ee_acc_mag(x), mode="max", edge=edge, min_gap=acc_gap, k_max=None, min_span=acc_span_min
        ),
    }


def match_sets(pred: np.ndarray, gt: np.ndarray, delta: float) -> dict[str, float]:
    pred = np.unique(np.asarray(pred, dtype=np.int64))
    gt = np.unique(np.asarray(gt, dtype=np.int64))
    if pred.size == 0 and gt.size == 0:
        return {"f1": 1.0, "prec": 1.0, "rec": 1.0, "n_pred": 0.0, "n_gt": 0.0, "hits": 0.0}
    if pred.size == 0:
        return {
            "f1": 0.0,
            "prec": 0.0,
            "rec": 0.0,
            "n_pred": 0.0,
            "n_gt": float(gt.size),
            "hits": 0.0,
        }
    if gt.size == 0:
        return {
            "f1": 0.0,
            "prec": 0.0,
            "rec": 1.0,
            "n_pred": float(pred.size),
            "n_gt": 0.0,
            "hits": 0.0,
        }
    taken: set[int] = set()
    hits = 0
    for p in pred.tolist():
        best_j = -1
        best_d = float(delta) + 1.0
        for j, g in enumerate(gt.tolist()):
            if j in taken:
                continue
            d = abs(int(p) - int(g))
            if d <= delta and d < best_d:
                best_d = float(d)
                best_j = j
        if best_j >= 0:
            taken.add(best_j)
            hits += 1
    prec = hits / pred.size
    rec = hits / gt.size
    f1 = 0.0 if prec + rec <= 0 else 2.0 * prec * rec / (prec + rec)
    return {
        "f1": float(f1),
        "prec": float(prec),
        "rec": float(rec),
        "n_pred": float(pred.size),
        "n_gt": float(gt.size),
        "hits": float(hits),
    }


def eligible_mask(t: int, edge: int) -> np.ndarray:
    m = np.ones(t, dtype=bool)
    e = max(int(edge), 0)
    if t > 0 and e > 0:
        m[: min(e, t)] = False
        m[max(t - e, 0) :] = False
    return m


def even_grid(k: int, t: int, edge: int) -> np.ndarray:
    k = max(int(k), 0)
    if k == 0 or t <= 0:
        return np.zeros((0,), dtype=np.int64)
    lo = min(max(int(edge), 0), t - 1)
    hi = max(t - 1 - max(int(edge), 0), lo)
    if k == 1:
        return np.asarray([(lo + hi) // 2], dtype=np.int64)
    raw = np.round(np.linspace(lo, hi, k)).astype(np.int64)
    keys = np.unique(np.clip(raw, lo, hi))
    if keys.size >= k:
        return keys[:k]
    extra = [i for i in range(lo, hi + 1) if i not in set(keys.tolist())]
    need = k - int(keys.size)
    fill = extra[:need]
    return np.asarray(sorted(keys.tolist() + fill), dtype=np.int64)


def topk_from_score(scores: np.ndarray, k: int, *, eligible: np.ndarray) -> np.ndarray:
    s = np.where(eligible, np.asarray(scores, dtype=np.float64), -np.inf)
    k = max(int(k), 0)
    if k == 0 or not np.any(np.isfinite(s)):
        return np.zeros((0,), dtype=np.int64)
    order = np.argsort(-s)
    out: list[int] = []
    for i in order.tolist():
        if not np.isfinite(s[i]):
            break
        out.append(int(i))
        if len(out) >= k:
            break
    return np.asarray(sorted(out), dtype=np.int64)


def topk_foot_speed_min(
    x: np.ndarray,
    k: int,
    *,
    edge: int,
    min_gap: int = 6,
) -> np.ndarray:
    """Same-K contact-like baseline: strongest per-foot speed troughs."""
    k = max(int(k), 0)
    if k == 0:
        return np.zeros((0,), dtype=np.int64)
    peaks = proxy_peaks(x, edge=max(int(edge), 4), foot_gap=min_gap)["foot_speed_min"]
    spd = foot_speed(x).mean(axis=1)
    if peaks.size >= k:
        order = peaks[np.argsort(spd[peaks])]
        return np.asarray(sorted(order[:k].tolist()), dtype=np.int64)
    elig = eligible_mask(int(x.shape[0]), edge)
    score = np.where(elig, -spd, -np.inf)
    return topk_from_score(score, k, eligible=elig)


def reconstruct_mpjpe(
    x: np.ndarray,
    keys: np.ndarray,
    *,
    interp: str,
    gp_lengthscale: float,
    gp_jitter: float,
    joint_weight: str = "legacy",
) -> float:
    x = np.asarray(x, dtype=np.float64)
    hat = interpolate(
        x,
        np.asarray(keys, dtype=np.int64),
        kind=interp,
        lengthscale=gp_lengthscale,
        jitter=gp_jitter,
    )
    energy = frame_energy(x - hat, joint_weights(int(x.shape[1]), joint_weight))
    return float(sequence_entropy(energy)["mpjpe"])


def grid_alignment(keys: np.ndarray, t: int, edge: int) -> dict[str, float]:
    keys = np.unique(np.asarray(keys, dtype=np.int64))
    k = int(keys.size)
    if k == 0:
        return {"mae": float("nan"), "spacing": float("nan"), "ratio": float("nan")}
    even = even_grid(k, t, edge)
    n = min(keys.size, even.size)
    mae = float(np.mean(np.abs(keys[:n].astype(np.float64) - even[:n].astype(np.float64))))
    lo = min(max(int(edge), 0), max(t - 1, 0))
    hi = max(t - 1 - max(int(edge), 0), lo)
    spacing = float(hi - lo) / float(max(k - 1, 1))
    ratio = mae / spacing if spacing > 1.0e-6 else float("nan")
    return {"mae": mae, "spacing": spacing, "ratio": ratio}


def gap_cv(keys: np.ndarray, t: int) -> float:
    keys = np.unique(np.asarray(keys, dtype=np.int64))
    if keys.size < 2:
        return float("nan")
    pts = np.concatenate(([0], keys, [max(int(t) - 1, 0)]))
    gaps = np.diff(pts).astype(np.float64)
    mean = float(gaps.mean())
    if mean <= 1.0e-6:
        return float("nan")
    return float(gaps.std() / mean)


def border_fraction(keys: np.ndarray, t: int, border: int = 4) -> float:
    keys = np.asarray(keys, dtype=np.int64)
    if keys.size == 0 or t <= 0:
        return 0.0
    b = max(int(border), 0)
    return float(np.mean((keys < b) | (keys >= t - b)))
