"""Motion-adaptive keyframe density prior.

Keyframe *rate* is a property of the temporal distribution of motion, not a
fixed K or a uniform NMS gap:

* high intensity + low spectral concentration (violent / irregular) → dense keys
* moderate intensity + a dominant frequency (steady periodic) → sparse keys
* near-zero intensity (idle) → very sparse keys

The prior is computed with ``torch.no_grad`` semantics at the call site
(inputs should be detached) so it is a *target*, not a path we invert through.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _smooth_time(x: torch.Tensor, kernel: int) -> torch.Tensor:
    """Causal-neutral moving average on the last axis of ``[B, T]``."""
    k = max(1, int(kernel))
    if k % 2 == 0:
        k += 1
    if k <= 1 or x.size(-1) <= 1:
        return x
    pad = k // 2
    y = F.avg_pool1d(x.unsqueeze(1), kernel_size=k, stride=1, padding=pad)
    return y.squeeze(1)


def _spectral_concentration(speed: torch.Tensor, eps: float) -> torch.Tensor:
    """Peak / total AC spectrum of a per-frame speed signal. High ⇒ periodic."""
    t = speed.size(1)
    if t < 4:
        return speed.new_zeros(speed.size(0))
    n = torch.arange(t, device=speed.device, dtype=speed.dtype)
    denom = max(t - 1, 1)
    hann = 0.5 - 0.5 * torch.cos(2.0 * math.pi * n / denom)
    # MPS rfft resizes an empty cache tensor; the prior is detached so CPU is fine.
    windowed = (speed.detach() * hann).contiguous().cpu()
    spec = torch.fft.rfft(windowed, dim=-1).abs()
    ac = spec[:, 1:]
    peak = ac.amax(dim=1)
    tot = ac.sum(dim=1).clamp_min(eps)
    conc = (peak / tot).clamp(0.0, 1.0)
    return conc.to(device=speed.device, dtype=speed.dtype)


def motion_density_prior(
    v: torch.Tensor,
    a: torch.Tensor,
    joint_weights: torch.Tensor,
    *,
    acc_weight: float = 0.5,
    rate_min: float = 0.03,
    rate_max: float = 0.22,
    intensity_ref: float = 8.0,
    smooth_kernel: int = 5,
    eps: float = 1e-6,
) -> dict[str, torch.Tensor]:
    """Build a per-frame density target from angular velocity / acceleration.

    Args:
        v, a: ``[B, T, J, C]`` angle-space derivatives (already wrapped).
        joint_weights: ``[J]`` positive weights.
        rate_min / rate_max: expected key *fraction* of frames (not a count).
        intensity_ref: energy scale (deg²/frame²) at which ``tanh`` saturates.

    Returns:
        dict with
          * ``energy`` ``[B, T]`` joint-weighted motion energy
          * ``pi`` ``[B, T]`` simplex over time (local placement)
          * ``target_rate`` ``[B]`` desired mean(s)
          * ``periodicity`` ``[B]``
          * ``intensity`` ``[B]`` in ``(0, 1)``
    """
    w = joint_weights.to(device=v.device, dtype=v.dtype)
    w = w / w.sum().clamp_min(eps)
    speed2 = (v.pow(2).sum(dim=-1) * w).sum(dim=-1)
    acc2 = (a.pow(2).sum(dim=-1) * w).sum(dim=-1)
    energy = speed2 + float(acc_weight) * acc2

    energy_s = _smooth_time(energy, smooth_kernel)
    tot = energy_s.sum(dim=1, keepdim=True)
    uniform = torch.full_like(energy_s, 1.0 / max(energy_s.size(1), 1))
    pi = torch.where(tot > eps, energy_s / tot.clamp_min(eps), uniform)

    mean_e = energy.mean(dim=1)
    intensity = torch.tanh(mean_e / (mean_e.new_tensor(float(intensity_ref)) + eps))
    periodicity = _spectral_concentration(speed2, eps)
    mix = intensity * (0.55 + 0.45 * (1.0 - periodicity))
    target_rate = float(rate_min) + (float(rate_max) - float(rate_min)) * mix

    return {
        "energy": energy,
        "energy_smooth": energy_s,
        "pi": pi,
        "target_rate": target_rate,
        "periodicity": periodicity,
        "intensity": intensity,
    }


def _shift_neighbors(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    left = torch.cat([x[:, :1], x[:, :-1]], dim=1)
    right = torch.cat([x[:, 1:], x[:, -1:]], dim=1)
    return left, right


def _local_max_gate(x: torch.Tensor, *, beta: float = 8.0, margin: float = 0.0) -> torch.Tensor:
    left, right = _shift_neighbors(x)
    neigh = torch.maximum(left, right)
    return torch.sigmoid(float(beta) * (x - neigh - float(margin)))


def _local_min_gate(x: torch.Tensor, *, beta: float = 8.0, margin: float = 0.0) -> torch.Tensor:
    left, right = _shift_neighbors(x)
    neigh = torch.minimum(left, right)
    return torch.sigmoid(float(beta) * (neigh - x - float(margin)))


# Compact-17 end-effectors: r_foot, l_foot, l_wrist, r_wrist.
_H36M17_EE = (3, 6, 13, 16)
_H36M17_FEET = (3, 6)


def semantic_event_salience(
    v: torch.Tensor,
    a: torch.Tensor,
    *,
    eps: float = 1e-6,
    smooth_kernel: int = 3,
    contact_span_ref: float = 40.0,
) -> dict[str, torch.Tensor]:
    """Peaked event map: end-effector inflections plus foot-speed minima.

    Returns ``event_salience`` ``[B, T]`` that is near zero except at local
    maxima of the mixed signal. Used as the slot placement target.
    """
    j = int(v.size(2))
    ee_idx = [i for i in _H36M17_EE if i < j] or list(range(j))
    foot_idx = [i for i in _H36M17_FEET if i < j]

    acc_ee = a[:, :, ee_idx, :].pow(2).sum(dim=-1).mean(dim=-1)
    acc_all = a.pow(2).sum(dim=-1).mean(dim=-1)

    if foot_idx:
        foot_spd = v[:, :, foot_idx, :].pow(2).sum(dim=-1).clamp_min(eps).sqrt().mean(dim=-1)
        span = (foot_spd.amax(dim=1, keepdim=True) - foot_spd.amin(dim=1, keepdim=True)).clamp_min(eps)
        active = span / (span + float(contact_span_ref))
        slow = 1.0 / (foot_spd + 0.5 * span.clamp_min(1.0) + eps)
        contact = slow * _local_min_gate(foot_spd) * active
    else:
        contact = v.new_zeros(v.size(0), v.size(1))

    # Body acceleration is a weak extra; it smears torso sway into extra peaks.
    raw = acc_ee + 0.1 * acc_all + 1.5 * contact
    raw = _smooth_time(raw, smooth_kernel)
    peak = raw * _local_max_gate(raw)
    return {
        "event_salience": peak,
        "event_raw": raw,
        "contact": contact,
        "acc_ee": acc_ee,
    }


def extract_event_peaks(
    salience: torch.Tensor,
    *,
    max_peaks: int = 12,
    edge_invalid: int = 4,
    min_gap: int = 8,
    rel_thresh: float = 0.2,
    eps: float = 1e-6,
) -> dict[str, torch.Tensor]:
    """Discrete event targets: local maxima of the cleaned salience map.

    Window-edge frames are zeroed (backward differences are not meaningful
    there). Remaining peaks are greedily NMS'd. Returns padded ``[B, N]``
    times / weights and a validity mask.
    """
    s = salience.detach()
    b, t = s.shape
    cleaned = s.clone()
    edge = max(int(edge_invalid), 0)
    if edge > 0 and t > 2 * edge:
        cleaned[:, :edge] = 0
        cleaned[:, t - edge :] = 0

    if t >= 3:
        left, right = _shift_neighbors(cleaned)
        is_max = (cleaned + 1.0e-12 >= left) & (cleaned + 1.0e-12 >= right)
        is_max[:, 0] = False
        is_max[:, -1] = False
        cand = cleaned * is_max.to(dtype=cleaned.dtype)
    else:
        cand = cleaned

    peak_max = cand.amax(dim=1, keepdim=True).clamp_min(eps)
    cand = torch.where(cand >= float(rel_thresh) * peak_max, cand, cand.new_zeros(()))

    n = max(int(max_peaks), 1)
    gap = max(int(min_gap), 1)
    work = cand.clone()
    times: list[torch.Tensor] = []
    weights: list[torch.Tensor] = []
    valid: list[torch.Tensor] = []
    grid = torch.arange(t, device=s.device).view(1, t)
    for _ in range(n):
        val, idx = work.max(dim=1)
        ok = val > eps
        times.append(idx.to(dtype=s.dtype))
        weights.append(val)
        valid.append(ok)
        near = (grid - idx.unsqueeze(1)).abs() <= gap
        work = work.masked_fill(near, 0.0)

    peak_times = torch.stack(times, dim=1)
    peak_weight = torch.stack(weights, dim=1)
    peak_valid = torch.stack(valid, dim=1)
    peak_weight = torch.where(peak_valid, peak_weight, peak_weight.new_zeros(()))
    n_peaks = peak_valid.to(dtype=s.dtype).sum(dim=1)
    return {
        "event_salience": cleaned,
        "peak_times": peak_times,
        "peak_weight": peak_weight,
        "peak_valid": peak_valid,
        "n_event_peaks": n_peaks,
    }
