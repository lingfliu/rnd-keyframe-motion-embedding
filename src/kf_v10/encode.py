"""Per-driver duration encoder. Used only when closed-form d is unidentifiable."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from kf_v10.skeleton import N_JOINTS

D_MIN = 8.0
D_MAX = 40.0
D_PRIOR = 16.0
FEAT_WINDOW = 8
HIDDEN = 128


def feat_dim(window: int = FEAT_WINDOW) -> int:
    return int(window) * N_JOINTS * 6 + N_JOINTS * 4


def d_to_log_d(d: float | np.ndarray, d_min: float = D_MIN, d_max: float = D_MAX) -> np.ndarray:
    d = np.clip(np.asarray(d, dtype=np.float64), d_min, d_max)
    return np.log(d).astype(np.float32)


def log_d_to_d(log_d: np.ndarray | torch.Tensor, d_min: float = D_MIN, d_max: float = D_MAX):
    if torch.is_tensor(log_d):
        return log_d.exp().clamp(min=float(d_min), max=float(d_max))
    return np.clip(np.exp(np.asarray(log_d, dtype=np.float64)), d_min, d_max)


def feature_vector(
    x: np.ndarray,
    vel: np.ndarray,
    t: int,
    c: np.ndarray,
    d_mask: np.ndarray,
    omega: np.ndarray,
    *,
    window: int = FEAT_WINDOW,
) -> np.ndarray:
    """Causal local window around key t. Relative xyz + vel, plus C/D/speed/ω."""
    t = int(t)
    w = int(window)
    t0 = max(0, t - w + 1)
    rel = x[t0 : t + 1] - x[t]
    vv = vel[t0 : t + 1]
    pad = w - int(rel.shape[0])
    if pad > 0:
        rel = np.concatenate([np.repeat(rel[:1], pad, axis=0), rel], axis=0)
        vv = np.concatenate([np.repeat(vv[:1], pad, axis=0), vv], axis=0)
    kin = np.concatenate([rel, vv], axis=-1).reshape(-1)
    speed = np.sqrt(np.sum(vel[t] * vel[t], axis=-1))
    flags = np.concatenate(
        [
            np.asarray(c, dtype=np.float64).reshape(-1),
            np.asarray(d_mask, dtype=np.float64).reshape(-1),
            speed.reshape(-1),
            np.asarray(omega, dtype=np.float64).reshape(-1),
        ]
    )
    return np.concatenate([kin, flags]).astype(np.float32)


class DurationEncoder(nn.Module):
    def __init__(self, *, window: int = FEAT_WINDOW, hidden: int = HIDDEN) -> None:
        super().__init__()
        dim = feat_dim(window)
        self.window = int(window)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, N_JOINTS),
        )
        prior = float(np.log(D_PRIOR))
        self.net[-1].bias.data.fill_(prior)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.net(feat)


def build_encoder(*, window: int = FEAT_WINDOW, hidden: int = HIDDEN) -> DurationEncoder:
    return DurationEncoder(window=window, hidden=hidden)


@torch.no_grad()
def predict_d(
    model: nn.Module,
    feat: np.ndarray,
    *,
    d_min: float = D_MIN,
    d_max: float = D_MAX,
    device: str = "cpu",
) -> np.ndarray:
    model.eval()
    x = torch.from_numpy(np.asarray(feat, dtype=np.float32).reshape(1, -1)).to(device)
    log_d = model(x).squeeze(0).cpu().numpy()
    return np.clip(np.exp(log_d), float(d_min), float(d_max)).astype(np.float64)


def save_encoder(path: str | Path, model: nn.Module, meta: dict[str, Any] | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.cpu().state_dict(),
        "window": int(getattr(model, "window", FEAT_WINDOW)),
        "hidden": HIDDEN,
        "meta": meta or {},
    }
    torch.save(payload, path)


def load_encoder(path: str | Path, *, device: str = "cpu") -> DurationEncoder:
    path = Path(path)
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    window = int(payload.get("window", FEAT_WINDOW))
    hidden = int(payload.get("hidden", HIDDEN))
    model = build_encoder(window=window, hidden=hidden)
    model.load_state_dict(payload["state_dict"])
    return model.to(device).eval()
