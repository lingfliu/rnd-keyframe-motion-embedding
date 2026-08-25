"""Train JointRoleNet on frozen iter9 role labels (CE + driver sparsity)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from kf_v9.effectors import ground_height
from kf_v10.roles import infer_roles as infer_roles_v10
from kf_v10.skeleton import FEET, N_JOINTS
from kf_v11.angles import kinematics_angle
from kf_v11.classify import (
    DRIVER,
    FK,
    SUPPORT,
    JointRoleNet,
    pack_window,
)

CLASS_NAMES = ("support", "fk", "driver")


def class_map(roles: dict[str, Any]) -> np.ndarray:
    c = np.asarray(roles["C"], dtype=bool)
    d = np.asarray(roles["D"], dtype=bool)
    y = np.full(N_JOINTS, FK, dtype=np.int64)
    y[c] = SUPPORT
    y[d] = DRIVER
    return y


def collect_teacher_samples(
    clips: list[dict],
    *,
    stride: int = 8,
    v_pin: float = 20.0,
    v_release: float = 34.0,
    omega_min: float = 0.018,
    max_drivers: int = 4,
) -> dict[str, np.ndarray]:
    """Walk each clip with frozen infer_roles; keep every ``stride`` frame."""
    feats: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    planted: list[float] = []
    role_kw = {
        "v_pin": v_pin,
        "v_release": v_release,
        "omega_min": omega_min,
        "max_drivers": max_drivers,
    }
    for i, item in enumerate(clips):
        x = np.asarray(item["pose"], dtype=np.float64)
        kin = kinematics_angle(x)
        xyz_vel = kin["xyz_vel"]
        floor = float(ground_height(x))
        prev_c = None
        t_end = int(x.shape[0])
        for t in range(t_end):
            roles = infer_roles_v10(
                x, xyz_vel, t, floor=floor, prev_c=prev_c, **role_kw
            )
            prev_c = roles["C"]
            if t % max(int(stride), 1) != 0:
                continue
            feat = pack_window(
                kin["xyz"],
                kin["ang_vel"],
                kin["ang_acc"],
                kin["xyz_vel"],
                floor,
                t,
            )
            y = class_map(roles)
            plant = float(np.any(x[t, list(FEET), 2] <= floor + 90.0))
            feats.append(feat)
            labels.append(y)
            planted.append(plant)
        if (i + 1) % 20 == 0 or i + 1 == len(clips):
            print(f"  teacher labeled {i + 1}/{len(clips)} clips, n={len(feats)}", flush=True)
    feat = np.stack(feats, axis=0)
    y = np.stack(labels, axis=0)
    plant = np.asarray(planted, dtype=np.float32)
    return {"feat": feat, "y": y, "planted": plant}


def class_weights(y: np.ndarray) -> np.ndarray:
    flat = np.asarray(y, dtype=np.int64).reshape(-1)
    counts = np.bincount(flat, minlength=3).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    w = counts.sum() / (3.0 * counts)
    return np.clip(w, 0.25, 12.0).astype(np.float32)


def train_role_net(
    data: dict[str, np.ndarray],
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    device: str,
    w_sparse: float = 0.2,
    model: JointRoleNet | None = None,
) -> tuple[JointRoleNet, dict[str, float]]:
    if model is None:
        model = JointRoleNet()
    model = model.to(device)
    model.train()
    y = data["y"]
    weights = torch.tensor(class_weights(y), device=device)
    ds = TensorDataset(
        torch.from_numpy(data["feat"]),
        torch.from_numpy(y.astype(np.int64)),
        torch.from_numpy(data["planted"]),
    )
    loader = DataLoader(ds, batch_size=int(batch_size), shuffle=True, drop_last=False)
    opt = torch.optim.Adam(model.parameters(), lr=float(lr))
    last = {"loss": 0.0, "ce": 0.0, "sparse": 0.0, "acc": 0.0}
    for ep in range(int(epochs)):
        tot = {"loss": 0.0, "ce": 0.0, "sparse": 0.0, "correct": 0.0, "n": 0.0}
        for feat, lab, plant in loader:
            feat = feat.to(device)
            lab = lab.to(device)
            plant = plant.to(device)
            log_p = model(feat, planted=plant)
            ce = torch.nn.functional.nll_loss(
                log_p.reshape(-1, 3),
                lab.reshape(-1),
                weight=weights,
            )
            p_drv = log_p.exp()[..., DRIVER].mean()
            loss = ce + float(w_sparse) * p_drv
            opt.zero_grad()
            loss.backward()
            opt.step()
            pred = log_p.argmax(dim=-1)
            bsz = int(lab.numel())
            tot["loss"] += float(loss.item()) * bsz
            tot["ce"] += float(ce.item()) * bsz
            tot["sparse"] += float(p_drv.item()) * int(lab.size(0))
            tot["correct"] += float((pred == lab).sum().item())
            tot["n"] += bsz
        n = max(tot["n"], 1.0)
        last = {
            "loss": tot["loss"] / n,
            "ce": tot["ce"] / n,
            "sparse": tot["sparse"] / max(len(loader.dataset), 1),
            "acc": tot["correct"] / n,
        }
        print(
            f"  epoch {ep + 1}/{epochs} loss={last['loss']:.4f} ce={last['ce']:.4f} "
            f"acc={last['acc']:.3f} p_drv={last['sparse']:.3f}",
            flush=True,
        )
    model.eval()
    return model, last


@torch.no_grad()
def agreement(
    model: JointRoleNet,
    data: dict[str, np.ndarray],
    *,
    device: str,
) -> dict[str, float]:
    model = model.to(device).eval()
    feat = torch.from_numpy(data["feat"]).to(device)
    y = torch.from_numpy(data["y"].astype(np.int64)).to(device)
    plant = torch.from_numpy(data["planted"]).to(device)
    pred_all = []
    bs = 128
    for i in range(0, feat.size(0), bs):
        log_p = model(feat[i : i + bs], planted=plant[i : i + bs])
        pred_all.append(log_p.argmax(dim=-1).cpu())
    pred = torch.cat(pred_all, dim=0).numpy()
    gold = data["y"]
    out: dict[str, float] = {
        "n": float(gold.size),
        "acc": float((pred == gold).mean()),
    }
    for k, name in enumerate(CLASS_NAMES):
        gold_k = gold == k
        pred_k = pred == k
        tp = float(np.sum(gold_k & pred_k))
        fp = float(np.sum(~gold_k & pred_k))
        fn = float(np.sum(gold_k & ~pred_k))
        prec = tp / max(tp + fp, 1e-8)
        rec = tp / max(tp + fn, 1e-8)
        f1 = 2 * prec * rec / max(prec + rec, 1e-8)
        out[f"{name}_prec"] = prec
        out[f"{name}_rec"] = rec
        out[f"{name}_f1"] = f1
        out[f"{name}_frac"] = float(gold_k.mean())
    return out
