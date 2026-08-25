"""Training losses for KFNetV6.

Detection path: used slot times are matched one-to-one to event peaks.
Idle slots are not false positives. Reconstruction terms are logged but
cartesian training sets their weights to 0.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from kf_v6.geometry import circular_delta, temporal_diff
from kf_v6.priors import extract_event_peaks


DEG2RAD = math.pi / 180.0


def _weighted_mean(per_joint: torch.Tensor, joint_weights: torch.Tensor, eps: float) -> torch.Tensor:
    """``per_joint`` is ``[B, T, J]``; returns a scalar mean over B, T with joint weights."""
    w = joint_weights.to(device=per_joint.device, dtype=per_joint.dtype)
    w = w / w.sum().clamp_min(eps)
    return (per_joint * w.view(1, 1, -1)).sum(dim=-1).mean()


def reconstruction_loss(
    x_hat: torch.Tensor,
    x: torch.Tensor,
    joint_weights: torch.Tensor,
    angle_mask: torch.Tensor,
    *,
    cartesian: bool = False,
    rec_ref: float = 50.0,
    translation_scale: float = 100.0,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pose residual.

    Cartesian: joint-weighted Euclidean in millimetres; ``rec`` is that distance
    divided by ``rec_ref`` so a 50 mm error is O(1). Angles: chord on Euler
    joints, scaled Euclidean on the root translation. ``mpjpe`` is always the
    weighted Euclidean residual in native units (mm or degrees).
    """
    delta = circular_delta(x_hat, x, angle_mask)
    dist = delta.pow(2).sum(dim=-1).clamp_min(eps).sqrt()
    mpjpe = _weighted_mean(dist, joint_weights, eps)
    if cartesian:
        rec = mpjpe / max(float(rec_ref), eps)
        return rec, mpjpe

    mask = angle_mask.to(dtype=x.dtype).view(1, 1, -1, 1)
    chord = 1.0 - torch.cos(delta * DEG2RAD)
    trans = (delta / float(translation_scale)).pow(2)
    per_ch = mask * chord + (1.0 - mask) * trans
    rec = _weighted_mean(per_ch.mean(dim=-1), joint_weights, eps)
    return rec, mpjpe


def dynamics_loss(
    x_hat: torch.Tensor,
    x: torch.Tensor,
    joint_weights: torch.Tensor,
    angle_mask: torch.Tensor,
    *,
    acc_weight: float = 0.5,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Match first and second differences, normalised by target energy so the scale is O(1)."""
    v = temporal_diff(x, angle_mask)
    a = temporal_diff(v, angle_mask)
    vh = temporal_diff(x_hat, angle_mask)
    ah = temporal_diff(vh, angle_mask)
    w = joint_weights.to(device=x.device, dtype=x.dtype)
    w = w / w.sum().clamp_min(eps)

    def _wmean(err: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        num = (err.pow(2).sum(dim=-1) * w).sum(dim=-1).mean()
        den = (ref.pow(2).sum(dim=-1) * w).sum(dim=-1).mean().clamp_min(eps)
        return num / den

    return _wmean(vh - v, v) + float(acc_weight) * _wmean(ah - a, a)


def density_rate_loss(score: torch.Tensor, target_rate: torch.Tensor) -> torch.Tensor:
    """``(mean_t κ_t - target_rate)^2``. Meaningful for independent gates."""
    return (score.mean(dim=1) - target_rate).pow(2).mean()


def placement_overlap_loss(
    score: torch.Tensor,
    pi: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Put key mass where the energy prior is high, without matching its shape.

    Minimised when the normalised gates overlap ``π``. Sparse peaks at energy
    modes are allowed; a KL to ``π`` would smear them back into the prior.
    """
    mass = score.sum(dim=1).clamp_min(eps)
    overlap = (score * pi).sum(dim=1) / mass
    return (1.0 - overlap).mean()


def peakiness_loss(score: torch.Tensor) -> torch.Tensor:
    """Bernoulli variance ``κ(1-κ)``. Zero iff every gate is 0 or 1."""
    return (score * (1.0 - score)).mean()


def spacing_loss(
    spacing: torch.Tensor,
    score: torch.Tensor,
    pi: torch.Tensor,
    target_rate: torch.Tensor,
    *,
    seq_len: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Match interpolator span to local prior spacing ``1 / (N π_t)``.

    Score is detached so this term does not fight peakiness on ``κ``.
    """
    t = float(seq_len)
    n_keys = (target_rate * t).clamp_min(1.0)
    d_tgt = (1.0 / (n_keys.unsqueeze(1) * pi + eps)).clamp(min=1.0, max=t)
    weight = score.detach()
    return (weight * (spacing.clamp_min(eps).log() - d_tgt.log()).pow(2)).mean()


def energy_weighted_rec_loss(
    dist: torch.Tensor,
    energy: torch.Tensor,
    joint_weights: torch.Tensor,
    *,
    rec_ref: float,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Penalise reconstruction error more on high-energy frames."""
    per_frame = _weighted_mean_per_frame(dist, joint_weights, eps)
    e = energy.detach()
    e_n = e / e.mean(dim=1, keepdim=True).clamp_min(eps)
    return (e_n * per_frame).mean() / max(float(rec_ref), eps)


def _weighted_mean_per_frame(
    per_joint: torch.Tensor, joint_weights: torch.Tensor, eps: float
) -> torch.Tensor:
    w = joint_weights.to(device=per_joint.device, dtype=per_joint.dtype)
    w = w / w.sum().clamp_min(eps)
    return (per_joint * w.view(1, 1, -1)).sum(dim=-1)


def slot_diversity_loss(
    slot_times: torch.Tensor,
    *,
    min_gap: float = 12.0,
) -> torch.Tensor:
    """Push the K slot locations apart along time."""
    ordered, _ = slot_times.sort(dim=1)
    gaps = ordered[:, 1:] - ordered[:, :-1]
    return F.relu(float(min_gap) - gaps).mean()


def slot_edge_penalty(
    slot_attn: torch.Tensor,
    *,
    margin: float = 12.0,
) -> torch.Tensor:
    """Soft border cost: ``e^{-t/σ} + e^{-(T-1-t)/σ}``. No hard box, so mass
    does not pile up on the inner edge of a margin.
    """
    sigma = max(float(margin), 1.0)
    t = int(slot_attn.size(-1))
    idx = torch.arange(t, device=slot_attn.device, dtype=slot_attn.dtype)
    last = float(max(t - 1, 0))
    weight = torch.exp(-idx / sigma) + torch.exp(-(last - idx) / sigma)
    return (slot_attn * weight.view(1, 1, -1)).sum(dim=-1).mean()


def slot_energy_place_loss(
    slot_attn: torch.Tensor,
    energy: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each slot should sit on a high-salience frame (max-normalised)."""
    e = energy.detach()
    e_n = e / e.amax(dim=1, keepdim=True).clamp_min(eps)
    gathered = (slot_attn * e_n.unsqueeze(1)).sum(dim=-1)
    return (1.0 - gathered).mean(), gathered.mean()


def slot_event_cover_loss(
    slot_attn: torch.Tensor,
    energy: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """The union of slots should cover event mass, not pile on one peak."""
    e = energy.detach()
    e_n = e / e.amax(dim=1, keepdim=True).clamp_min(eps)
    union = slot_attn.amax(dim=1)
    cover = (union * e_n).sum(dim=-1) / e_n.sum(dim=-1).clamp_min(eps)
    return (1.0 - cover).mean()


def _log_sinkhorn(log_score: torch.Tensor, iters: int = 12) -> torch.Tensor:
    """Row/column log-normalisation. ``log_score`` is ``[B, R, C]``."""
    out = log_score
    n_iter = max(int(iters), 1)
    for _ in range(n_iter):
        out = out - torch.logsumexp(out, dim=-1, keepdim=True)
        out = out - torch.logsumexp(out, dim=-2, keepdim=True)
    return out


def used_slot_gap_loss(
    slot_times: torch.Tensor,
    usage: torch.Tensor,
    *,
    min_gap: float = 12.0,
) -> torch.Tensor:
    """Separate *used* slots. Idle slots do not push each other apart."""
    k = int(slot_times.size(1))
    if k <= 1:
        return slot_times.new_zeros(())
    pair = usage.unsqueeze(2) * usage.unsqueeze(1)
    delta = (slot_times.unsqueeze(2) - slot_times.unsqueeze(1)).abs()
    eye = torch.eye(k, device=slot_times.device, dtype=slot_times.dtype).unsqueeze(0)
    return (F.relu(float(min_gap) - delta) * pair * (1.0 - eye)).mean()


def slot_event_match_loss(
    slot_times: torch.Tensor,
    usage: torch.Tensor,
    event: torch.Tensor,
    *,
    slot_attn: torch.Tensor | None = None,
    match_delta: float = 8.0,
    lambda_fp: float = 1.0,
    lambda_fn: float = 1.0,
    max_peaks: int = 12,
    edge_invalid: int = 4,
    peak_min_gap: int = 8,
    sinkhorn_iters: int = 12,
    match_temp: float = 0.25,
    seq_len: int | None = None,
    min_gap: float = 12.0,
    eps: float = 1e-6,
) -> dict[str, torch.Tensor]:
    """One-to-one matching of used slot times to event peaks.

    Cost of a match is ``|t-p| / T``. Unmatched used slots are false positives;
    unmatched peaks are false negatives. Idle slots (``u_k ≈ 0``) go to the
    dustbin and are not penalised.
    """
    peaks = extract_event_peaks(
        event,
        max_peaks=max_peaks,
        edge_invalid=edge_invalid,
        min_gap=peak_min_gap,
        eps=eps,
    )
    t_len = float(seq_len if seq_len is not None else event.size(-1))
    t_len = max(t_len, 1.0)
    delta = max(float(match_delta), 1.0)
    p_t = peaks["peak_times"]
    p_w = peaks["peak_weight"]
    p_ok = peaks["peak_valid"]
    u = usage.clamp(0.0, 1.0)
    dist = (slot_times.unsqueeze(2) - p_t.unsqueeze(1)).abs()
    can = p_ok.unsqueeze(1) & (dist <= delta)
    cost = dist / t_len
    tau = max(float(match_temp), 1.0e-3)
    neg_inf = -1.0e4
    log_u = torch.log(u.clamp_min(eps))
    log_idle = torch.log((1.0 - u).clamp_min(eps))
    log_s = -cost / tau + log_u.unsqueeze(-1)
    log_s = torch.where(can, log_s, log_s.new_full((), neg_inf))

    b, k, n = log_s.shape
    log_aug = log_s.new_full((b, k + 1, n + 1), 0.0)
    log_aug[:, :k, :n] = log_s
    log_aug[:, :k, n] = log_idle
    log_aug[:, k, :n] = -1.0
    log_aug[:, k, n] = 0.0
    log_aug[:, k, :n] = torch.where(
        p_ok, log_aug[:, k, :n], log_aug.new_full((), neg_inf)
    )

    assign = _log_sinkhorn(log_aug, iters=sinkhorn_iters).exp()
    p_kn = assign[:, :k, :n] * can.to(dtype=assign.dtype)
    pred_bin = assign[:, :k, n]
    peak_bin = assign[:, k, :n]

    w = torch.where(p_ok, p_w, p_w.new_zeros(()))
    w_sum = w.sum(dim=1, keepdim=True).clamp_min(eps)
    w_n = w / w_sum

    hit = (p_kn * cost).sum(dim=(1, 2))
    fp = (u * pred_bin).sum(dim=1)
    fn = (w_n * peak_bin).sum(dim=1)
    use_term = (p_kn.sum(dim=-1) * (1.0 - u)).sum(dim=1)
    gap = used_slot_gap_loss(slot_times, u, min_gap=min_gap)
    slot = (
        hit.mean()
        + float(lambda_fp) * fp.mean()
        + float(lambda_fn) * fn.mean()
        + 0.25 * use_term.mean()
        + 0.1 * gap
    )
    hard_times = (
        slot_attn.argmax(dim=-1).to(dtype=slot_times.dtype)
        if slot_attn is not None
        else slot_times
    )
    hard = _hard_match_metrics(
        hard_times, u, p_t, p_ok, delta=delta, seq_len=t_len
    )
    return {
        "slot_loss": slot,
        "match_hit": hit.mean(),
        "match_fp": fp.mean(),
        "match_fn": fn.mean(),
        "slot_energy": p_kn.sum(dim=(1, 2)).mean(),
        "n_event_peaks": peaks["n_event_peaks"].mean(),
        "n_used_slots": u.sum(dim=1).mean(),
        "event_salience": peaks["event_salience"],
        "peak_times": p_t,
        "peak_valid": p_ok,
        **hard,
    }


def _hard_match_metrics(
    slot_times: torch.Tensor,
    usage: torch.Tensor,
    peak_times: torch.Tensor,
    peak_valid: torch.Tensor,
    *,
    delta: float,
    seq_len: float,
    use_thresh: float = 0.5,
) -> dict[str, torch.Tensor]:
    """Greedy one-to-one F1 on argmax-rounded times (logging only)."""
    with torch.no_grad():
        pred = slot_times.round().long()
        used = usage >= float(use_thresh)
        t_max = max(int(round(seq_len)) - 1, 0)
        pred = pred.clamp(0, t_max)
        gt = peak_times.round().long().clamp(0, t_max)
        b = int(pred.size(0))
        hits = 0
        n_pred = 0
        n_gt = 0
        border = 0
        dist_sum = 0.0
        dist_n = 0
        dlim = float(delta)
        for i in range(b):
            ps = pred[i][used[i]].tolist()
            seen: set[int] = set()
            uniq: list[int] = []
            for p in ps:
                ip = int(p)
                if ip not in seen:
                    seen.add(ip)
                    uniq.append(ip)
            gs = [int(g) for g, ok in zip(gt[i].tolist(), peak_valid[i].tolist()) if ok]
            n_pred += len(uniq)
            n_gt += len(gs)
            taken: set[int] = set()
            for p in uniq:
                if p <= 2 or p >= t_max - 2:
                    border += 1
                best_j = -1
                best_d = dlim + 1.0
                for j, g in enumerate(gs):
                    if j in taken:
                        continue
                    d = abs(p - g)
                    if d <= dlim and d < best_d:
                        best_d = float(d)
                        best_j = j
                if best_j >= 0:
                    taken.add(best_j)
                    hits += 1
                    dist_sum += best_d
                    dist_n += 1
        prec = hits / max(n_pred, 1)
        rec = hits / max(n_gt, 1)
        f1 = 0.0 if prec + rec <= 0 else 2.0 * prec * rec / (prec + rec)
        z = slot_times.new_zeros(())
        return {
            "event_hit": z.new_tensor(rec),
            "event_prec": z.new_tensor(prec),
            "event_f1": z.new_tensor(f1),
            "event_dist": z.new_tensor(dist_sum / max(dist_n, 1)),
            "border_key_rate": z.new_tensor(border / max(n_pred, 1)),
        }


def compute_losses(
    *,
    x: torch.Tensor,
    x_hat: torch.Tensor,
    score: torch.Tensor,
    spacing: torch.Tensor,
    prior: dict[str, torch.Tensor],
    joint_weights: torch.Tensor,
    angle_mask: torch.Tensor,
    dyn_acc_weight: float,
    cartesian: bool,
    rec_ref: float = 50.0,
    translation_scale: float = 100.0,
    slot_attn: torch.Tensor | None = None,
    slot_times: torch.Tensor | None = None,
    slot_usage: torch.Tensor | None = None,
    slot_min_gap: float = 12.0,
    slot_edge_margin: float = 8.0,
    match_delta: float = 8.0,
    lambda_fp: float = 1.0,
    lambda_fn: float = 1.0,
    max_event_peaks: int = 12,
    event_edge: int = 4,
    event_peak_gap: int = 8,
    sinkhorn_iters: int = 12,
    match_temp: float = 0.25,
    eps: float = 1e-6,
) -> dict[str, torch.Tensor]:
    rec, mpjpe = reconstruction_loss(
        x_hat,
        x,
        joint_weights,
        angle_mask,
        cartesian=cartesian,
        rec_ref=rec_ref,
        translation_scale=translation_scale,
        eps=eps,
    )
    dyn = dynamics_loss(
        x_hat, x, joint_weights, angle_mask, acc_weight=dyn_acc_weight, eps=eps
    )
    rate = density_rate_loss(score, prior["target_rate"])
    place = placement_overlap_loss(score, prior["pi"], eps=eps)
    peak = peakiness_loss(score)
    dur = spacing_loss(
        spacing,
        score,
        prior["pi"],
        prior["target_rate"],
        seq_len=int(x.size(1)),
        eps=eps,
    )
    delta = circular_delta(x_hat, x, angle_mask)
    dist = delta.pow(2).sum(dim=-1).clamp_min(eps).sqrt()
    mkin_ref = rec_ref if cartesian else 10.0
    event = prior.get("event_salience", prior["energy"])
    mkin = energy_weighted_rec_loss(
        dist, event, joint_weights, rec_ref=mkin_ref, eps=eps
    )
    z = x.new_zeros(())
    if slot_attn is not None and slot_times is not None and slot_usage is not None:
        match = slot_event_match_loss(
            slot_times,
            slot_usage,
            event,
            slot_attn=slot_attn,
            match_delta=match_delta,
            lambda_fp=lambda_fp,
            lambda_fn=lambda_fn,
            max_peaks=max_event_peaks,
            edge_invalid=event_edge,
            peak_min_gap=event_peak_gap,
            sinkhorn_iters=sinkhorn_iters,
            match_temp=match_temp,
            seq_len=int(x.size(1)),
            min_gap=slot_min_gap,
            eps=eps,
        )
        slot = match["slot_loss"]
        gathered_e = match["slot_energy"]
        event_stats = {
            "event_hit": match["event_hit"],
            "event_prec": match["event_prec"],
            "event_f1": match["event_f1"],
            "event_dist": match["event_dist"],
            "border_key_rate": match["border_key_rate"],
            "match_hit": match["match_hit"],
            "match_fp": match["match_fp"],
            "match_fn": match["match_fn"],
            "n_event_peaks": match["n_event_peaks"],
            "n_used_slots": match["n_used_slots"],
        }
    else:
        slot = z
        gathered_e = z
        event_stats = {
            "event_hit": z,
            "event_prec": z,
            "event_f1": z,
            "event_dist": z,
            "border_key_rate": z,
            "match_hit": z,
            "match_fp": z,
            "match_fn": z,
            "n_event_peaks": z,
            "n_used_slots": z,
        }
    return {
        "rec_loss": rec,
        "mpjpe": mpjpe,
        "dyn_loss": dyn,
        "density_rate_loss": rate,
        "density_place_loss": place,
        "duration_loss": dur,
        "motion_kinematic_loss": mkin,
        "sparse_loss": peak,
        "slot_loss": slot,
        "slot_energy": gathered_e,
        "event_hit": event_stats["event_hit"],
        "event_prec": event_stats["event_prec"],
        "event_f1": event_stats["event_f1"],
        "event_dist": event_stats["event_dist"],
        "border_key_rate": event_stats["border_key_rate"],
        "match_hit": event_stats["match_hit"],
        "match_fp": event_stats["match_fp"],
        "match_fn": event_stats["match_fn"],
        "n_event_peaks": event_stats["n_event_peaks"],
        "n_used_slots": event_stats["n_used_slots"],
        "keyframe_count_loss": rate,
        "avg_target_rate": prior["target_rate"].mean(),
        "avg_periodicity": prior["periodicity"].mean(),
        "avg_intensity": prior["intensity"].mean(),
    }


def training_loss(aux: dict[str, torch.Tensor], weights: dict[str, float]) -> torch.Tensor:
    return (
        float(weights["w_rec"]) * aux["rec_loss"]
        + float(weights["w_dyn"]) * aux["dyn_loss"]
        + float(weights["w_rate"]) * aux["density_rate_loss"]
        + float(weights["w_place"]) * aux["density_place_loss"]
        + float(weights.get("w_dur", 0.0)) * aux["duration_loss"]
        + float(weights["w_mkin"]) * aux["motion_kinematic_loss"]
        + float(weights.get("w_sparse", 0.0)) * aux["sparse_loss"]
        + float(weights.get("w_slot", 0.0)) * aux["slot_loss"]
        + float(weights.get("w_bias", 0.0)) * aux.get("bias_l2", aux["slot_loss"].new_zeros(()))
    )
