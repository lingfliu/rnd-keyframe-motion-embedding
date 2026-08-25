"""Interpolation between sparse keyframes.

Cartesian slot path: linear interpolation of unit bone directions (then FK)
and of the root translation. Queries outside the first/last slot extrapolate
the end segment. No window-endpoint ground truth, no cubic Hermite, no
per-frame copy.

Angle / gate path: ``interpolate_from_gates`` keeps the older Hermite mix.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from kf_v6.geometry import bone_vectors, fk_from_bone_directions


def apply_endpoint_floor(kappa: torch.Tensor, floor: float) -> torch.Tensor:
    """Guarantee well-posed interpolation without counting as a detected key.

    Only the interpolator sees this; reported ``κ`` is unchanged. Frame 0 and
    ``T-1`` get a small mass so left/right keys always exist.
    """
    if floor <= 0.0:
        return kappa
    t = kappa.size(1)
    floor_t = kappa.new_zeros(kappa.size(0), t)
    idx = torch.tensor([0, t - 1], device=kappa.device)
    floor_t[:, idx] = float(floor)
    return torch.maximum(kappa, floor_t)


def local_max_prominence(
    kappa: torch.Tensor,
    *,
    beta: float = 12.0,
    margin: float = 0.02,
) -> torch.Tensor:
    """``κ`` times a soft indicator that t is a strict local maximum.

    Plateaus score near 0: ``sigmoid(-β · margin)``. Isolated peaks stay close
    to ``κ``. This is the copy gate *before* spacing suppression.
    """
    k_left = torch.cat([kappa[:, :1], kappa[:, :-1]], dim=1)
    k_right = torch.cat([kappa[:, 1:], kappa[:, -1:]], dim=1)
    neigh = torch.maximum(k_left, k_right)
    peak = torch.sigmoid(float(beta) * (kappa - neigh - float(margin)))
    return kappa * peak


def local_softmax_center(
    score: torch.Tensor,
    radius: int,
    *,
    tau: float = 0.08,
    pad_value: float = -1.0e4,
) -> torch.Tensor:
    """Differentiable share of ``score`` at the centre of each ``2r+1`` window.

    Isolated peaks get share ≈ 1. A flat field is uniform ``1/(2r+1)``.
    Padding uses ``pad_value`` so missing neighbours do not compete.
    """
    r = max(int(radius), 1)
    t = float(tau)
    padded = F.pad(score, (r, r), value=float(pad_value))
    windows = padded.unfold(dimension=-1, size=2 * r + 1, step=1)
    logits = windows / max(t, 1.0e-4)
    log_share = logits[:, :, r] - torch.logsumexp(logits, dim=-1)
    return torch.exp(log_share)


def copy_gates(
    kappa: torch.Tensor,
    *,
    min_gap: int,
    beta: float = 12.0,
    margin: float = 0.02,
    tau: float = 0.08,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Copy mass: local-max prominence times a soft window softmax.

    The softmax is the differentiable stand-in for unique-window NMS, so the
    first peak can grow under reconstruction error.
    """
    del eps
    prominence = local_max_prominence(kappa, beta=beta, margin=margin)
    share = local_softmax_center(prominence, radius=min_gap, tau=tau)
    copy = prominence * share
    tlen = int(kappa.size(1))
    idx = torch.arange(tlen, device=kappa.device)
    interior = ((idx > 0) & (idx < tlen - 1)).to(dtype=kappa.dtype)
    return copy * interior


def nearest_key_weights(
    kappa: torch.Tensor,
    *,
    side: str,
    min_gap: int = 12,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Soft one-hot over the nearest key on ``side``.

    ``kappa`` is ``[B, T]`` in ``(0, 1)``. Returns ``[B, T_query, T_key]``.

    Left: ``P(m = last key ≤ t - min_gap)`` (frame 0 is always eligible).
    Right: ``P(m = first key ≥ t + min_gap)`` (frame ``T-1`` is always eligible).

    Excluding a neighbourhood of the query stops uniform gates from collapsing
    to an identity reconstruction.
    """
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side}")
    k = kappa.clamp(min=eps, max=1.0 - eps)
    log_k = torch.log(k)
    log_surv_step = torch.log1p(-k)
    prefix = torch.cumsum(log_surv_step, dim=1)
    zeros = prefix.new_zeros(prefix.size(0), 1)
    prefix_pad = torch.cat([zeros, prefix], dim=1)

    t = k.size(1)
    gap = max(int(min_gap), 1)
    q = torch.arange(t, device=k.device)
    t_idx = q.view(1, t, 1)
    m_idx = q.view(1, 1, t)
    log_k_m = log_k.unsqueeze(1)

    if side == "left":
        log_surv = prefix.unsqueeze(2) - prefix.unsqueeze(1)
        mask = (m_idx <= (t_idx - gap)) | (m_idx == 0)
    else:
        pad_t = prefix_pad[:, :t]
        log_surv = pad_t.unsqueeze(1) - pad_t.unsqueeze(2)
        mask = (m_idx >= (t_idx + gap)) | (m_idx == (t - 1))

    log_w = log_k_m + log_surv
    log_w = log_w.masked_fill(~mask, -1.0e9)
    return torch.softmax(log_w, dim=-1)


def gather_keys(
    weights: torch.Tensor,
    x: torch.Tensor,
    v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply ``[B, T, T]`` key weights to pose / velocity / time.

    Returns ``(x_key, v_key, t_key)`` with shapes ``[B, T, J, C]``,
    ``[B, T, J, C]``, ``[B, T]``.
    """
    x_key = torch.einsum("btm,bmjc->btjc", weights, x)
    v_key = torch.einsum("btm,bmjc->btjc", weights, v)
    t_idx = torch.arange(x.size(1), device=x.device, dtype=x.dtype)
    t_key = torch.einsum("btm,m->bt", weights, t_idx)
    return x_key, v_key, t_key


def hermite_interpolate(
    x_left: torch.Tensor,
    v_left: torch.Tensor,
    t_left: torch.Tensor,
    x_right: torch.Tensor,
    v_right: torch.Tensor,
    t_right: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Cubic Hermite between left and right keys. ``t`` is the query index."""
    t = x_left.size(1)
    query = torch.arange(t, device=x_left.device, dtype=x_left.dtype).view(1, t)
    span = (t_right - t_left).clamp_min(eps)
    alpha = ((query - t_left) / span).clamp(0.0, 1.0)
    same = (t_right - t_left).abs() < 1.0e-3

    a = alpha.unsqueeze(-1).unsqueeze(-1)
    a2 = a * a
    a3 = a2 * a
    h00 = 2.0 * a3 - 3.0 * a2 + 1.0
    h10 = a3 - 2.0 * a2 + a
    h01 = -2.0 * a3 + 3.0 * a2
    h11 = a3 - a2
    seg = span.unsqueeze(-1).unsqueeze(-1)
    x_hat = h00 * x_left + h10 * seg * v_left + h01 * x_right + h11 * seg * v_right
    return torch.where(same.unsqueeze(-1).unsqueeze(-1), x_left, x_hat)


def nearest_segment_weights(
    t_keys: torch.Tensor,
    seq_len: int,
    *,
    tau: float = 1.0,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Soft left/right keys for the segment covering each query.

    Interior: nearest earlier and later slot. Before the first slot / after the
    last, use the first or last pair so the query is linearly *extrapolated*
    rather than held. ``t_keys`` is ``[B, K]``, sorted. Returns
    ``(w_left, w_right)`` each ``[B, T, K]``.
    """
    b, k = t_keys.shape
    if k == 1:
        w = t_keys.new_ones(b, seq_len, 1)
        return w, w

    query = torch.arange(seq_len, device=t_keys.device, dtype=t_keys.dtype).view(1, seq_len, 1)
    tk = t_keys.unsqueeze(1)
    left_ok = tk <= query + 1.0e-3
    right_ok = tk >= query - 1.0e-3
    any_left = left_ok.any(dim=-1, keepdim=True)
    any_right = right_ok.any(dim=-1, keepdim=True)

    earliest = torch.zeros_like(left_ok)
    earliest[..., 0] = True
    second = torch.zeros_like(left_ok)
    second[..., 1] = True
    latest = torch.zeros_like(right_ok)
    latest[..., -1] = True
    penult = torch.zeros_like(right_ok)
    penult[..., -2] = True

    left_mask = torch.where(any_left, left_ok, earliest)
    right_mask = torch.where(any_right, right_ok, latest)
    right_mask = torch.where(any_left, right_mask, second)
    left_mask = torch.where(any_right, left_mask, penult)

    dist_left = (query - tk).abs()
    dist_right = (tk - query).abs()
    scale = max(float(tau), eps)
    log_l = (-dist_left / scale).masked_fill(~left_mask, -1.0e9)
    log_r = (-dist_right / scale).masked_fill(~right_mask, -1.0e9)
    return torch.softmax(log_l, dim=-1), torch.softmax(log_r, dim=-1)


def _lerp_alpha(
    t_left: torch.Tensor,
    t_right: torch.Tensor,
    seq_len: int,
    *,
    eps: float,
    alpha_min: float = -1.0,
    alpha_max: float = 2.0,
) -> torch.Tensor:
    query = torch.arange(seq_len, device=t_left.device, dtype=t_left.dtype).view(1, seq_len)
    span = (t_right - t_left).clamp_min(eps)
    alpha = ((query - t_left) / span).clamp(float(alpha_min), float(alpha_max))
    same = (t_right - t_left).abs() < 1.0e-3
    return torch.where(same, torch.zeros_like(alpha), alpha)


def interpolate_from_slots(
    x: torch.Tensor,
    attn: torch.Tensor,
    *,
    bone_parents: torch.Tensor,
    bone_children: torch.Tensor,
    num_joints: int,
    cartesian: bool = True,
    nearest_tau: float = 1.0,
    eps: float = 1e-6,
) -> dict[str, torch.Tensor]:
    """Linear interpolation between K slots, extrapolated outside the span.

    Cartesian: lerp unit bone directions (renormalise) and root translation,
    then FK with window-mean bone lengths. Queries before the first slot or
    after the last use the end segment (no hold, no endpoint ground truth).
    """
    b, n_slots, t = attn.shape
    t_idx = torch.arange(t, device=x.device, dtype=x.dtype)
    t_s = torch.einsum("bkt,t->bk", attn, t_idx)
    order = torch.argsort(t_s, dim=1)
    t_sorted = torch.gather(t_s, 1, order)
    w_l, w_r = nearest_segment_weights(t_sorted, t, tau=nearest_tau, eps=eps)
    t_l = torch.einsum("btk,bk->bt", w_l, t_sorted)
    t_r = torch.einsum("btk,bk->bt", w_r, t_sorted)
    alpha = _lerp_alpha(t_l, t_r, t, eps=eps)
    a = alpha.unsqueeze(-1).unsqueeze(-1)

    if cartesian and int(bone_children.numel()) > 0:
        _, direction, length = bone_vectors(x, bone_parents, bone_children, eps=eps)
        length_ref = length.mean(dim=1, keepdim=True).detach()
        u_s = torch.einsum("bkt,btec->bkec", attn, direction)
        u_s = u_s / u_s.pow(2).sum(dim=-1, keepdim=True).clamp_min(eps).sqrt()
        root_s = torch.einsum("bkt,btc->bkc", attn, x[:, :, 0, :])
        key_idx = order.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, u_s.size(2), u_s.size(3))
        u_sorted = torch.gather(u_s, 1, key_idx)
        root_sorted = torch.gather(root_s, 1, order.unsqueeze(-1).expand(-1, -1, root_s.size(-1)))
        u_l = torch.einsum("btk,bkec->btec", w_l, u_sorted)
        u_r = torch.einsum("btk,bkec->btec", w_r, u_sorted)
        root_l = torch.einsum("btk,bkc->btc", w_l, root_sorted)
        root_r = torch.einsum("btk,bkc->btc", w_r, root_sorted)
        u_hat = (1.0 - a) * u_l + a * u_r
        u_hat = u_hat / u_hat.pow(2).sum(dim=-1, keepdim=True).clamp_min(eps).sqrt()
        root_hat = (1.0 - alpha.unsqueeze(-1)) * root_l + alpha.unsqueeze(-1) * root_r
        length_bt = length_ref.expand(-1, t, -1, -1)
        x_hat = fk_from_bone_directions(
            root_hat, u_hat, length_bt, bone_parents, bone_children, num_joints
        )
    else:
        x_s = torch.einsum("bkt,btjc->bkjc", attn, x)
        key_idx = order.view(b, n_slots, 1, 1).expand(-1, -1, x.size(2), x.size(3))
        x_sorted = torch.gather(x_s, 1, key_idx)
        x_l = torch.einsum("btk,bkjc->btjc", w_l, x_sorted)
        x_r = torch.einsum("btk,bkjc->btjc", w_r, x_sorted)
        x_hat = (1.0 - a) * x_l + a * x_r

    spacing = (t_r - t_l).clamp_min(1.0)
    copy_gate = attn.max(dim=1).values
    return {
        "x_hat": x_hat,
        "x_hermite": x_hat,
        "x_left": x_hat,
        "x_right": x_hat,
        "t_left": t_l,
        "t_right": t_r,
        "spacing": spacing,
        "w_left": w_l,
        "w_right": w_r,
        "copy_gate": copy_gate,
        "slot_times": t_s,
    }


def interpolate_from_gates(
    x: torch.Tensor,
    v: torch.Tensor,
    kappa: torch.Tensor,
    *,
    endpoint_floor: float = 0.05,
    min_gap: int = 12,
    copy_tau: float = 0.08,
    eps: float = 1e-6,
) -> dict[str, torch.Tensor]:
    """Hermite reconstruction; copy GT only at spaced local maxima of ``κ``.

    ``x, v`` are ``[B, T, J, C]``; ``kappa`` is ``[B, T]``.
    Interpolator events are the copy gates (plus endpoint anchors). Non-peak
    frames cannot copy the observation by raising ``κ``.
    """
    copy = copy_gates(kappa, min_gap=min_gap, tau=copy_tau, eps=eps)
    kappa_interp = apply_endpoint_floor(copy, endpoint_floor)
    w_left = nearest_key_weights(kappa_interp, side="left", min_gap=min_gap, eps=eps)
    w_right = nearest_key_weights(kappa_interp, side="right", min_gap=min_gap, eps=eps)
    x_l, v_l, t_l = gather_keys(w_left, x, v)
    x_r, v_r, t_r = gather_keys(w_right, x, v)
    x_hermite = hermite_interpolate(x_l, v_l, t_l, x_r, v_r, t_r, eps=eps)
    blend = copy.unsqueeze(-1).unsqueeze(-1)
    x_hat = blend * x + (1.0 - blend) * x_hermite
    spacing = (t_r - t_l).clamp_min(1.0)
    return {
        "x_hat": x_hat,
        "x_hermite": x_hermite,
        "x_left": x_l,
        "x_right": x_r,
        "t_left": t_l,
        "t_right": t_r,
        "spacing": spacing,
        "w_left": w_left,
        "w_right": w_right,
        "kappa_interp": kappa_interp,
        "copy_gate": copy,
    }
