"""Duration-encoder losses. Residual terms stay on drivers, backward only."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def duration_loss(
    log_d_pred: torch.Tensor,
    log_d_star: torch.Tensor,
    mask: torch.Tensor,
    weight: torch.Tensor,
    *,
    d_min: float,
    d_max: float,
    w_d: float,
    w_short: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Per-joint log-d on unidentifiable drivers only. No 1/d sparsity."""
    w = mask * weight
    denom = w.sum().clamp(min=1.0)
    l_d = (w * (log_d_pred - log_d_star) ** 2).sum() / denom
    d_pred = torch.exp(log_d_pred).clamp(min=float(d_min), max=float(d_max))
    l_short = (w * F.relu(float(d_min) - d_pred) ** 2).sum() / denom
    loss = float(w_d) * l_d + float(w_short) * l_short
    n = mask.sum().clamp(min=1.0)
    mean_d = (d_pred * mask).sum() / n
    parts = {
        "loss": float(loss.detach()),
        "l_d": float(l_d.detach()),
        "l_short": float(l_short.detach()),
        "mean_d": float(mean_d.detach()),
        "n_learn": float(mask.sum().detach()),
    }
    return loss, parts
