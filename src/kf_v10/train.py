"""Train per-driver duration encoder. Closed-form d is not a target."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from kf_v8.labels import load_split_clips
from kf_v10.detect import extract_keys
from kf_v10.encode import (
    D_MAX,
    D_MIN,
    D_PRIOR,
    FEAT_WINDOW,
    build_encoder,
    d_to_log_d,
    feature_vector,
    save_encoder,
)
from kf_v10.losses import duration_loss
from kf_v10.residual import impulse_hold, kinematics, snapshot
from kf_v9.effectors import ground_height

MAX_KEYS_PER_CLIP = 40


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train kf_v10 per-driver duration encoder.")
    p.add_argument("--data-root", type=str, default="runs/human36m_xyz")
    p.add_argument("--run-dir", type=str, default="runs/kf_v10/iter10")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--detect-rounds", type=int, default=1)
    p.add_argument("--max-clips", type=int, default=0)
    p.add_argument("--eps", type=float, default=80.0)
    p.add_argument("--min-gap", type=int, default=6)
    p.add_argument("--d-prior", type=float, default=D_PRIOR)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--w-d", type=float, default=1.0)
    p.add_argument("--w-short", type=float, default=0.2)
    p.add_argument("--d-min-pref", type=float, default=D_MIN)
    return p.parse_args()


def resolve_device(pref: str) -> str:
    if pref and pref not in {"auto", ""}:
        return str(pref)
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def default_detect_kw(args: argparse.Namespace | None = None) -> dict:
    if args is None:
        return {
            "anchor_end": 2,
            "eps": 80.0,
            "min_gap": 6,
            "v_pin": 20.0,
            "v_release": 34.0,
            "omega_min": 0.018,
            "max_drivers": 4,
            "d_min": float(D_MIN),
            "d_max": float(D_MAX),
            "driver_scale": 0.4,
        }
    return {
        "anchor_end": 2,
        "eps": float(args.eps),
        "min_gap": int(args.min_gap),
        "v_pin": 20.0,
        "v_release": 34.0,
        "omega_min": 0.018,
        "max_drivers": 4,
        "d_min": float(args.d_min_pref),
        "d_max": float(D_MAX),
        "driver_scale": 0.4,
    }


def _thin_keys(keys: np.ndarray, limit: int) -> np.ndarray:
    keys = np.unique(np.asarray(keys, dtype=np.int64))
    if keys.size <= int(limit):
        return keys
    idx = np.unique(np.round(np.linspace(0, keys.size - 1, int(limit))).astype(np.int64))
    return keys[idx]


def _snap_kw(detect_kw: dict) -> dict:
    return {
        "v_pin": float(detect_kw.get("v_pin", 20.0)),
        "v_release": float(detect_kw.get("v_release", 34.0)),
        "omega_min": float(detect_kw.get("omega_min", 0.018)),
        "max_drivers": int(detect_kw.get("max_drivers", 4)),
        "d_min": float(detect_kw.get("d_min", D_MIN)),
        "d_max": float(detect_kw.get("d_max", D_MAX)),
        "g": float(detect_kw.get("g", -63.0)),
    }


def collect_samples(
    clips: list[dict],
    *,
    detect_kw: dict,
    encoder: object | None,
    device: str,
    max_keys: int = MAX_KEYS_PER_CLIP,
) -> dict[str, np.ndarray]:
    feats: list[np.ndarray] = []
    log_star: list[np.ndarray] = []
    mask: list[np.ndarray] = []
    weight: list[np.ndarray] = []
    d_min = float(detect_kw.get("d_min", D_MIN))
    d_max = float(detect_kw.get("d_max", D_MAX))
    skw = _snap_kw(detect_kw)
    extract = {k: v for k, v in detect_kw.items() if k != "g"}
    for i, item in enumerate(clips):
        x, vel, acc = kinematics(np.asarray(item["pose"], dtype=np.float64))
        out = extract_keys(x, encoder=encoder, device=device, **extract)
        keys = _thin_keys(out["keys"], max_keys)
        floor = ground_height(x)
        for t in keys.tolist():
            t = int(t)
            if t < 2 or t >= x.shape[0] - 1:
                continue
            st = snapshot(
                x,
                vel,
                acc,
                t,
                floor=floor,
                prev_c=None,
                encoder=encoder,
                device=device,
                **skw,
            )
            learn = np.asarray(st["learn"], dtype=np.float32)
            if not np.any(learn):
                continue
            d_star = np.zeros(17, dtype=np.float32)
            w = np.zeros(17, dtype=np.float32)
            for j in np.flatnonzero(learn).tolist():
                d_star[j] = np.float32(
                    impulse_hold(vel, t, j, d_min=d_min, d_max=d_max)
                )
                speed = float(np.linalg.norm(vel[t, j]))
                w[j] = np.float32(np.clip(speed / 40.0, 0.25, 2.0))
            feats.append(feature_vector(x, vel, t, st["C"], st["D"], st["omega"]))
            log_star.append(d_to_log_d(d_star, d_min=d_min, d_max=d_max))
            mask.append(learn)
            weight.append(w)
        if (i + 1) % 10 == 0 or i + 1 == len(clips):
            print(f"  labeled {i + 1}/{len(clips)} samples={len(feats)}", flush=True)
    if not feats:
        raise ValueError("no unidentifiable driver samples")
    return {
        "feat": np.stack(feats, axis=0),
        "log_d_star": np.stack(log_star, axis=0),
        "mask": np.stack(mask, axis=0),
        "weight": np.stack(weight, axis=0),
    }


def train_encoder(
    data: dict[str, np.ndarray],
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    device: str,
    loss_kw: dict,
    model: torch.nn.Module | None = None,
) -> torch.nn.Module:
    if model is None:
        model = build_encoder()
    model = model.to(device)
    model.train()
    ds = TensorDataset(
        torch.from_numpy(data["feat"]),
        torch.from_numpy(data["log_d_star"]),
        torch.from_numpy(data["mask"]),
        torch.from_numpy(data["weight"]),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    last: dict[str, float] = {}
    for ep in range(epochs):
        totals: dict[str, float] = {}
        n = 0
        for feat, log_star, mask, w in loader:
            feat = feat.to(device)
            log_pred = model(feat)
            loss, parts = duration_loss(
                log_pred,
                log_star.to(device),
                mask.to(device),
                w.to(device),
                **loss_kw,
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            bsz = int(feat.size(0))
            n += bsz
            for k, v in parts.items():
                totals[k] = totals.get(k, 0.0) + float(v) * bsz
        last = {k: v / max(n, 1) for k, v in totals.items()}
        if (ep + 1) % 5 == 0 or ep == 0:
            print(
                f"  epoch {ep + 1}/{epochs} loss={last['loss']:.4f} "
                f"d={last['mean_d']:.2f} ld={last['l_d']:.3f} n={last['n_learn']:.1f}",
                flush=True,
            )
    model.eval()
    return model


def default_loss_kw(args: argparse.Namespace | None = None) -> dict:
    if args is None:
        return {
            "d_min": float(D_MIN),
            "d_max": float(D_MAX),
            "w_d": 1.0,
            "w_short": 0.2,
        }
    return {
        "d_min": float(args.d_min_pref),
        "d_max": float(D_MAX),
        "w_d": float(args.w_d),
        "w_short": float(args.w_short),
    }


def run_detect_rounds(
    clips: list[dict],
    *,
    detect_kw: dict,
    epochs: int,
    batch_size: int,
    lr: float,
    device: str,
    detect_rounds: int,
    loss_kw: dict,
    encoder: object | None = None,
) -> torch.nn.Module:
    model = encoder
    for rnd in range(int(detect_rounds)):
        print(f"Round {rnd + 1}/{detect_rounds}: label d* for unidentifiable D", flush=True)
        data = collect_samples(clips, detect_kw=detect_kw, encoder=model, device=device)
        n_learn = float(data["mask"].sum())
        print(f"  samples={len(data['feat'])} learn_joints={n_learn:.0f}", flush=True)
        model = train_encoder(
            data,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            device=device,
            loss_kw=loss_kw,
            model=model,
        )
    assert model is not None
    return model


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root).expanduser().resolve()
    run_dir = Path(args.run_dir).expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(str(args.device))
    clips = load_split_clips(data_root, "train")
    if int(args.max_clips) > 0:
        clips = clips[: int(args.max_clips)]
    detect_kw = default_detect_kw(args)
    loss_kw = default_loss_kw(args)
    print(f"device={device} clips={len(clips)} loss={loss_kw}", flush=True)
    model = run_detect_rounds(
        clips,
        detect_kw=detect_kw,
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        lr=float(args.lr),
        device=device,
        detect_rounds=int(args.detect_rounds),
        loss_kw=loss_kw,
    )
    ckpt = run_dir / "encoder.pt"
    save_encoder(
        ckpt,
        model,
        {
            "window": FEAT_WINDOW,
            "detect": detect_kw,
            "loss": loss_kw,
        },
    )
    summary = {
        "n_train_clips": len(clips),
        "detect_rounds": int(args.detect_rounds),
        "epochs": int(args.epochs),
        "device": device,
        "checkpoint": str(ckpt),
        "detect": detect_kw,
        "loss": loss_kw,
    }
    (run_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
