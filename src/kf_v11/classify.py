"""Support / FK / driver labels: frozen iter9 rules + review JointRoleNet."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from kf_v10.roles import infer_roles as infer_roles_v10
from kf_v10.roles import roles_changed as roles_changed_v10
from kf_v10.skeleton import FEET, HANDS, HIPS, KNEES, N_JOINTS, NAMES, PARENT

SUPPORT, FK, DRIVER = 0, 1, 2
CLASS_NAMES = ("support", "fk", "driver")
FEAT_WINDOW = 8
TOKEN_DIM = 32


def map_v10(roles: dict[str, Any]) -> dict[str, Any]:
    """C/D/S → support/driver/fk. Same masks, new names."""
    c = np.asarray(roles["C"], dtype=bool)
    d = np.asarray(roles["D"], dtype=bool)
    fk = ~c & ~d
    out = dict(roles)
    out["support"] = c
    out["driver"] = d
    out["fk"] = fk
    out["n_support"] = int(np.sum(c))
    out["n_driver"] = int(np.sum(d))
    out["n_fk"] = int(np.sum(fk))
    out["joints_support"] = [NAMES[i] for i in np.flatnonzero(c).tolist()]
    out["joints_driver"] = [NAMES[i] for i in np.flatnonzero(d).tolist()]
    out["joints_fk"] = [NAMES[i] for i in np.flatnonzero(fk).tolist()]
    return out


def infer_roles(
    x: np.ndarray,
    vel: np.ndarray,
    t: int,
    *,
    role_net: JointRoleNet | None = None,
    role_seq: list[dict[str, Any]] | None = None,
    device: str = "cpu",
    kin: dict[str, np.ndarray] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Rule classifier, or JointRoleNet if ``role_net`` / ``role_seq`` is set."""
    if role_seq is not None:
        return role_seq[int(t)]
    if role_net is None:
        return map_v10(infer_roles_v10(x, vel, t, **kwargs))
    return roles_from_net(x, vel, t, role_net=role_net, device=device, kin=kin, **kwargs)


def roles_from_net(
    x: np.ndarray,
    vel: np.ndarray,
    t: int,
    *,
    role_net: JointRoleNet,
    device: str = "cpu",
    kin: dict[str, np.ndarray] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    from kf_v9.effectors import ground_height
    from kf_v11.angles import kinematics_angle

    t = int(t)
    x = np.asarray(x, dtype=np.float64)
    if kin is None:
        kin = kinematics_angle(x)
    floor = float(kwargs["floor"]) if kwargs.get("floor") is not None else float(ground_height(x))
    feat = pack_window(
        kin["xyz"],
        kin["ang_vel"],
        kin["ang_acc"],
        kin["xyz_vel"],
        floor,
        t,
        window=int(getattr(role_net, "window", FEAT_WINDOW)),
    )
    planted = bool(np.any(x[t, list(FEET), 2] <= floor + float(kwargs.get("z_contact", 90.0))))
    role_net = role_net.to(device).eval()
    with torch.no_grad():
        inp = torch.from_numpy(feat).unsqueeze(0).to(device)
        flag = torch.tensor([1.0 if planted else 0.0], device=device)
        log_p = role_net(inp, planted=flag)
    decoded = decode_roles(log_p, planted=planted)
    support = np.asarray(decoded["support"], dtype=bool)
    driver = np.asarray(decoded["driver"], dtype=bool)
    fk = np.asarray(decoded["fk"], dtype=bool)
    return {
        "t": t,
        "C": support,
        "D": driver,
        "S": fk,
        "support": support,
        "driver": driver,
        "fk": fk,
        "n_support": int(np.sum(support)),
        "n_driver": int(np.sum(driver)),
        "n_fk": int(np.sum(fk)),
        "joints_support": [NAMES[i] for i in np.flatnonzero(support).tolist()],
        "joints_driver": [NAMES[i] for i in np.flatnonzero(driver).tolist()],
        "joints_fk": [NAMES[i] for i in np.flatnonzero(fk).tolist()],
        "speed": np.sqrt(np.sum(vel[t] * vel[t], axis=-1)),
    }


@torch.no_grad()
def roles_sequence_from_net(
    x: np.ndarray,
    *,
    role_net: JointRoleNet,
    device: str = "cpu",
    kin: dict[str, np.ndarray],
    floor: float,
    z_contact: float = 90.0,
    batch_size: int = 64,
) -> list[dict[str, Any]]:
    """All-frame JointRoleNet labels (same decode as ``roles_from_net``)."""
    x = np.asarray(x, dtype=np.float64)
    t_end = int(x.shape[0])
    window = int(getattr(role_net, "window", FEAT_WINDOW))
    feats = np.stack(
        [
            pack_window(
                kin["xyz"],
                kin["ang_vel"],
                kin["ang_acc"],
                kin["xyz_vel"],
                floor,
                t,
                window=window,
            )
            for t in range(t_end)
        ],
        axis=0,
    )
    planted = np.asarray(
        [
            float(np.any(x[t, list(FEET), 2] <= float(floor) + float(z_contact)))
            for t in range(t_end)
        ],
        dtype=np.float32,
    )
    role_net = role_net.to(device).eval()
    chunks: list[torch.Tensor] = []
    feat_t = torch.from_numpy(feats)
    plant_t = torch.from_numpy(planted)
    bs = max(int(batch_size), 1)
    for i in range(0, t_end, bs):
        log_p = role_net(
            feat_t[i : i + bs].to(device),
            planted=plant_t[i : i + bs].to(device),
        )
        chunks.append(log_p.cpu())
    log_p = torch.cat(chunks, dim=0)
    vel = kin["xyz_vel"]
    out: list[dict[str, Any]] = []
    for t in range(t_end):
        decoded = decode_roles(log_p[t : t + 1], planted=bool(planted[t]))
        support = np.asarray(decoded["support"], dtype=bool)
        driver = np.asarray(decoded["driver"], dtype=bool)
        fk = np.asarray(decoded["fk"], dtype=bool)
        out.append(
            {
                "t": t,
                "C": support,
                "D": driver,
                "S": fk,
                "support": support,
                "driver": driver,
                "fk": fk,
                "n_support": int(np.sum(support)),
                "n_driver": int(np.sum(driver)),
                "n_fk": int(np.sum(fk)),
                "joints_support": [NAMES[i] for i in np.flatnonzero(support).tolist()],
                "joints_driver": [NAMES[i] for i in np.flatnonzero(driver).tolist()],
                "joints_fk": [NAMES[i] for i in np.flatnonzero(fk).tolist()],
                "speed": np.sqrt(np.sum(vel[t] * vel[t], axis=-1)),
            }
        )
    return out


def support_changed(prev: dict[str, Any], now: dict[str, Any]) -> bool:
    return bool(roles_changed_v10(prev, now))


def invalid_driver_mask(*, planted: bool) -> np.ndarray:
    """True where a joint must not be a driver."""
    bad = np.zeros(N_JOINTS, dtype=bool)
    bad[list(HANDS)] = True
    if planted:
        bad[list(FEET)] = True
        bad[list(KNEES)] = True
        bad[list(HIPS)] = True
        bad[0] = True
    return bad


class JointRoleNet(nn.Module):
    """Per-joint 3-way role classifier. Review architecture; not used in detect yet.

    Tokens: one per compact-17 joint. A 2-layer joint Transformer mixes the
    skeleton; a depthwise conv mixes a causal time window. Softmax over
    {support, FK, driver} per joint. Hard masks kill illegal drivers and
    collapse two stance feet to one.
    """

    def __init__(self, *, window: int = FEAT_WINDOW, dim: int = TOKEN_DIM, heads: int = 4) -> None:
        super().__init__()
        self.window = int(window)
        self.dim = int(dim)
        in_ch = 3 + 3 + 3 + 1 + 1 + 3
        self.lift = nn.Linear(in_ch, dim)
        enc = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=int(heads),
            dim_feedforward=dim * 4,
            batch_first=True,
            dropout=0.0,
            activation="gelu",
        )
        self.joint_enc = nn.TransformerEncoder(enc, num_layers=2)
        self.time_mix = nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.head = nn.Linear(dim, 3)
        self.register_buffer(
            "parent_idx",
            torch.tensor(PARENT, dtype=torch.long),
            persistent=False,
        )

    def forward(self, feat: torch.Tensor, *, planted: torch.Tensor | None = None) -> torch.Tensor:
        """``feat`` [B, W, 17, C] causal window, last step is now.

        Returns log-probs [B, 17, 3].
        """
        b, w, j, _c = feat.shape
        tok = self.lift(feat)
        tok = tok.reshape(b * w, j, self.dim)
        tok = self.joint_enc(tok)
        tok = tok.reshape(b, w, j, self.dim)
        tok = tok.permute(0, 2, 3, 1).reshape(b * j, self.dim, w)
        tok = self.time_mix(tok)
        now = tok[:, :, -1].reshape(b, j, self.dim)
        logits = self.head(now)
        logits = self.apply_masks(logits, planted=planted)
        return F.log_softmax(logits, dim=-1)

    def apply_masks(
        self,
        logits: torch.Tensor,
        *,
        planted: torch.Tensor | None,
    ) -> torch.Tensor:
        out = logits.clone()
        out[:, list(HANDS), DRIVER] = -50.0
        if planted is not None:
            flag = planted.to(dtype=logits.dtype).view(-1, 1)
            block = torch.zeros_like(out[:, :, DRIVER])
            for idx in list(FEET) + list(KNEES) + list(HIPS) + [0]:
                block[:, idx] = 1.0
            out[:, :, DRIVER] = out[:, :, DRIVER] - 50.0 * flag * block
        return out


def save_role_net(path: str | Path, model: JointRoleNet, meta: dict[str, Any] | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "window": int(model.window),
            "dim": int(model.dim),
            "meta": meta or {},
        },
        path,
    )


def load_role_net(path: str | Path, *, device: str = "cpu") -> JointRoleNet:
    path = Path(path)
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    model = JointRoleNet(
        window=int(payload.get("window", FEAT_WINDOW)),
        dim=int(payload.get("dim", TOKEN_DIM)),
    )
    model.load_state_dict(payload["state_dict"])
    return model.to(device).eval()


def decode_roles(log_p: torch.Tensor, *, planted: bool) -> dict[str, np.ndarray]:
    """Greedy 3-way labels with exclusive stance foot."""
    p = log_p.detach().cpu().numpy()
    if p.ndim == 3:
        p = p[0]
    cls = np.argmax(p, axis=-1)
    support = cls == SUPPORT
    feet = [j for j in FEET if bool(support[j])]
    if len(feet) > 1:
        best = max(feet, key=lambda j: float(p[j, SUPPORT]))
        for j in feet:
            if j != best:
                support[j] = False
                cls[j] = FK
    if planted:
        for j in list(FEET) + list(KNEES) + list(HIPS) + [0]:
            if cls[j] == DRIVER:
                cls[j] = FK
    for j in HANDS:
        if cls[j] == DRIVER:
            cls[j] = FK
    driver = cls == DRIVER
    support = cls == SUPPORT
    fk = ~support & ~driver
    return {"support": support, "driver": driver, "fk": fk, "class": cls}


def pack_window(
    xyz: np.ndarray,
    ang_vel: np.ndarray,
    ang_acc: np.ndarray,
    xyz_vel: np.ndarray,
    floor: float,
    t: int,
    *,
    window: int = FEAT_WINDOW,
) -> np.ndarray:
    """Causal [W, 17, C] feature window ending at t."""
    t = int(t)
    w = int(window)
    t0 = max(0, t - w + 1)
    sl = slice(t0, t + 1)
    rel = xyz[sl] - xyz[t, :1]
    dirs = xyz[sl] * 0.0
    for j in range(1, N_JOINTS):
        p = int(PARENT[j])
        b = xyz[sl, j] - xyz[sl, p]
        n = np.linalg.norm(b, axis=-1, keepdims=True) + 1e-8
        dirs[:, j] = b / n
    z = xyz[sl, :, 2:3] - float(floor)
    spd = np.linalg.norm(xyz_vel[sl], axis=-1, keepdims=True)
    feat = np.concatenate(
        [rel, ang_vel[sl], ang_acc[sl], z, spd, dirs],
        axis=-1,
    )
    pad = w - int(feat.shape[0])
    if pad > 0:
        feat = np.concatenate([np.repeat(feat[:1], pad, axis=0), feat], axis=0)
    return feat.astype(np.float32)
