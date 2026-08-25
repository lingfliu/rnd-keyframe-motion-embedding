"""Frozen kinematic event peaks used as the v7 candidate pool.

Peaks come from ``kf_v6.priors.semantic_event_salience`` (end-effector
acceleration + foot-speed minima). They are not training labels: the detector
only *selects among* them by leftover entropy.
"""

from __future__ import annotations

import numpy as np
import torch

from kf_v6.geometry import temporal_diff
from kf_v6.priors import extract_event_peaks, semantic_event_salience


def event_peak_times(
    x: np.ndarray,
    *,
    edge: int = 4,
    max_peaks: int = 12,
    min_gap: int = 8,
) -> np.ndarray:
    xt = torch.from_numpy(np.asarray(x, dtype=np.float32)).unsqueeze(0)
    v = temporal_diff(xt, None)
    a = temporal_diff(v, None)
    sal = semantic_event_salience(v, a)["event_salience"]
    ev = extract_event_peaks(sal, max_peaks=max_peaks, edge_invalid=edge, min_gap=min_gap)
    times = ev["peak_times"][0].cpu().numpy()
    valid = ev["peak_valid"][0].cpu().numpy().astype(bool)
    return np.asarray(times[valid], dtype=np.int64)
