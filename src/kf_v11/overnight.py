"""Three training rounds of JointRoleNet on frozen iter9 labels, then val detect.

    PYTHONPATH=src python -u -m kf_v11.overnight --max-rounds 3 --run-dir runs/kf_v11/role_net
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from kf_v8.labels import load_split_clips
from kf_v10.train import resolve_device
from kf_v11.classify import save_role_net
from kf_v11.run import evaluate_split, extract_kwargs
from kf_v11.train import agreement, collect_teacher_samples, train_role_net


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="kf_v11 JointRoleNet rounds on frozen iter9 labels.")
    p.add_argument("--data-root", type=str, default="runs/human36m_xyz")
    p.add_argument("--run-dir", type=str, default="runs/kf_v11/role_net")
    p.add_argument("--max-rounds", type=int, default=3)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--w-sparse", type=float, default=0.2)
    p.add_argument("--stride", type=int, default=8)
    p.add_argument("--max-train-clips", type=int, default=0)
    p.add_argument("--max-val-clips", type=int, default=0)
    p.add_argument("--max-pred-windows", type=int, default=0)
    p.add_argument("--device", type=str, default="gpu")
    p.add_argument(
        "--rule-metrics",
        type=str,
        default="runs/kf_v11/metrics.json",
        help="Frozen rule-only val metrics used as the STATUS baseline row.",
    )
    p.add_argument("--skip-detect", action="store_true", help="Only train + agreement, no val detect.")
    return p.parse_args()


def _utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _num(value: object, digits: int = 1) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}"


def _playback(row: dict) -> dict:
    if row.get("playback"):
        return dict(row["playback"])
    det = row.get("detect") or {}
    recon = det.get("recon") or {}
    pred = det.get("predict_1s") or {}
    return {
        "v11": ((recon.get("v11") or {}).get("mpjpe_mm")),
        "hold": ((recon.get("hold") or {}).get("mpjpe_mm")),
        "even": ((recon.get("even") or {}).get("mpjpe_mm")),
        "pred_v11": pred.get("v11_mpjpe_mm"),
        "pred_last": pred.get("last_mpjpe_mm"),
        "mean_d": det.get("mean_d", row.get("mean_d")),
        "mean_n_keys": det.get("mean_n_keys", row.get("mean_n_keys")),
        "mean_n_residual": det.get("mean_n_residual", row.get("mean_n_residual")),
        "mean_n_support": det.get("mean_n_support", row.get("mean_n_support")),
    }


def rule_row(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    recon = payload.get("recon") or {}
    pred = payload.get("predict_1s") or {}
    return {
        "round": "rules",
        "mean_n_keys": payload.get("mean_n_keys"),
        "mean_n_residual": payload.get("mean_n_residual"),
        "mean_n_support": payload.get("mean_n_support"),
        "mean_d": payload.get("mean_d"),
        "playback": {
            "v11": (recon.get("v11") or {}).get("mpjpe_mm"),
            "hold": (recon.get("hold") or {}).get("mpjpe_mm"),
            "even": (recon.get("even") or {}).get("mpjpe_mm"),
            "pred_v11": pred.get("v11_mpjpe_mm"),
            "pred_last": pred.get("last_mpjpe_mm"),
        },
        "agreement": None,
    }


def _status_md(path: Path, rows: list[dict], cfg: dict, note: str, baseline: dict | None) -> None:
    lines = [
        "# kf_v11 JointRoleNet iteration",
        "",
        f"Updated: `{_utc()}`",
        "",
        note,
        "",
        "Teacher: frozen iter9 `infer_roles`. Loss: class-weighted CE + 0.2 driver sparsity.",
        "Detect uses the net after each round. `rules` is the frozen rule-only val (`runs/kf_v11/metrics.json`).",
        "Do not overwrite that file. Reconstruction is whole-body vs GT; 1s F-roll is prediction.",
        "",
        "## Current config",
        "",
        "```json",
        json.dumps(cfg, indent=2),
        "```",
        "",
        "## Rounds",
        "",
        "| round | keys | residual | support | mean d | v11 | hold | even | 1s v11 | 1s last |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    shown = ([baseline] if baseline is not None else []) + list(rows)
    for r in shown:
        pb = _playback(r)
        lines.append(
            "| {rnd} | {k} | {rs} | {sp} | {d} | {v11} | {h} | {ev} | {p} | {pl} |".format(
                rnd=r.get("round"),
                k=_num(r.get("mean_n_keys", pb.get("mean_n_keys"))),
                rs=_num(r.get("mean_n_residual", pb.get("mean_n_residual"))),
                sp=_num(r.get("mean_n_support", pb.get("mean_n_support"))),
                d=_num(r.get("mean_d", pb.get("mean_d"))),
                v11=_num(pb.get("v11")),
                h=_num(pb.get("hold")),
                ev=_num(pb.get("even")),
                p=_num(pb.get("pred_v11")),
                pl=_num(pb.get("pred_last")),
            )
        )
    lines.extend(
        [
            "",
            "## Agreement vs iter9 teacher (val frames)",
            "",
            "| round | acc | support F1 | fk F1 | driver F1 |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in rows:
        ag = r.get("agreement") or {}
        if not ag:
            continue
        lines.append(
            "| {rnd} | {acc} | {sf} | {ff} | {df} |".format(
                rnd=r.get("round"),
                acc=_num(ag.get("acc"), 3),
                sf=_num(ag.get("support_f1"), 3),
                ff=_num(ag.get("fk_f1"), 3),
                df=_num(ag.get("driver_f1"), 3),
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root).expanduser().resolve()
    run_dir = Path(args.run_dir).expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    pref = str(args.device).lower()
    device = resolve_device("auto" if pref in {"gpu", "auto", ""} else pref)
    dummy = argparse.Namespace(
        eps=80.0,
        min_gap=6,
        v_pin=20.0,
        v_release=34.0,
        omega_min=0.018,
        max_drivers=4,
        d_min=8.0,
        d_max=40.0,
        driver_scale=0.4,
        no_entropy=False,
    )
    extract_kw = extract_kwargs(dummy)
    cfg = {
        "detect": {k: v for k, v in extract_kw.items() if k not in {"role_net", "kin"}},
        "loss": {"ce": "class_weighted", "w_sparse": float(args.w_sparse)},
        "train": {
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
            "max_rounds": int(args.max_rounds),
            "stride": int(args.stride),
            "device": device,
        },
    }
    rule_path = Path(args.rule_metrics).expanduser()
    if not rule_path.is_absolute():
        rule_path = Path.cwd() / rule_path
    baseline = rule_row(rule_path) if rule_path.exists() else None
    banner = (
        f"iter start utc={_utc()} device={device} "
        f"rounds={args.max_rounds} epochs={args.epochs}"
    )
    print(banner, flush=True)
    _write(run_dir / "config.json", {"start": banner, "cfg": cfg})
    _status_md(
        run_dir / "STATUS.md",
        [],
        cfg,
        banner + ". Waiting for round 1. `rules` is the frozen rule-only val.",
        baseline,
    )

    cache_train = run_dir / "teacher_train.npz"
    cache_val = run_dir / "teacher_val.npz"
    if cache_train.exists() and cache_val.exists():
        print(f"loading cached teacher labels from {run_dir}", flush=True)
        with np.load(cache_train) as z:
            train_data = {k: np.asarray(z[k]) for k in ("feat", "y", "planted")}
        with np.load(cache_val) as z:
            val_data = {k: np.asarray(z[k]) for k in ("feat", "y", "planted")}
    else:
        train_clips = load_split_clips(data_root, "train")
        if int(args.max_train_clips) > 0:
            train_clips = train_clips[: int(args.max_train_clips)]
        print(f"device={device} train_clips={len(train_clips)} collecting teacher labels", flush=True)
        t0 = time.time()
        train_data = collect_teacher_samples(train_clips, stride=int(args.stride))
        print(f"train samples={len(train_data['y'])} in {time.time() - t0:.1f}s", flush=True)
        val_clips = load_split_clips(data_root, "val")
        val_data = collect_teacher_samples(val_clips, stride=max(int(args.stride), 8))
        print(f"val samples={len(val_data['y'])}", flush=True)
        np.savez_compressed(cache_train, **train_data)
        np.savez_compressed(cache_val, **val_data)
    print(
        f"device={device} train_n={len(train_data['y'])} val_n={len(val_data['y'])}",
        flush=True,
    )

    model = None
    history: list[dict] = []
    best: dict = {"score": 1e18, "round": None}
    for rnd in range(1, int(args.max_rounds) + 1):
        print(f"\n===== round {rnd}/{args.max_rounds} =====", flush=True)
        t0 = time.time()
        model, train_last = train_role_net(
            train_data,
            epochs=int(args.epochs),
            batch_size=int(args.batch_size),
            lr=float(args.lr),
            device=device,
            w_sparse=float(args.w_sparse),
            model=model,
        )
        model = model.to(device)
        ag = agreement(model, val_data, device=device)
        print(json.dumps({"agreement": ag}, indent=2), flush=True)
        ckpt = run_dir / f"role_net_round_{rnd:02d}.pt"
        save_role_net(
            ckpt,
            model,
            {"round": rnd, "agreement": ag, "train": train_last},
        )
        model = model.to(device)
        det: dict = {}
        if not args.skip_detect:
            print(f"val detect with net after round {rnd}", flush=True)
            payload = evaluate_split(
                data_root=data_root,
                split="val",
                extract_kw=extract_kw,
                prefix_len=64,
                horizon=12,
                pred_stride=76,
                max_clips=int(args.max_val_clips),
                max_pred_windows=int(args.max_pred_windows),
                role_net=model,
                device=device,
            )
            det = payload["summary"]
            rnd_dir = run_dir / f"round_{rnd:02d}"
            rnd_dir.mkdir(parents=True, exist_ok=True)
            _write(rnd_dir / "metrics.json", det)
            with (rnd_dir / "reports.jsonl").open("w", encoding="utf-8") as f:
                for item in payload["reports"]:
                    f.write(json.dumps(item) + "\n")
            (run_dir / "metrics.json").write_text(
                json.dumps(det, indent=2) + "\n", encoding="utf-8"
            )
        recon = (det.get("recon") or {}) if det else {}
        pred = (det.get("predict_1s") or {}) if det else {}
        row = {
            "round": rnd,
            "utc": _utc(),
            "seconds": time.time() - t0,
            "train": train_last,
            "agreement": ag,
            "mean_n_keys": det.get("mean_n_keys"),
            "mean_n_residual": det.get("mean_n_residual"),
            "mean_n_support": det.get("mean_n_support"),
            "mean_n_driver_onset": det.get("mean_n_driver_onset"),
            "mean_d": det.get("mean_d"),
            "playback": {
                "v11": (recon.get("v11") or {}).get("mpjpe_mm"),
                "hold": (recon.get("hold") or {}).get("mpjpe_mm"),
                "even": (recon.get("even") or {}).get("mpjpe_mm"),
                "pred_v11": pred.get("v11_mpjpe_mm"),
                "pred_last": pred.get("last_mpjpe_mm"),
            },
        }
        history.append(row)
        _write(run_dir / "history.json", {"rounds": history})
        v11 = row["playback"]["v11"]
        even = row["playback"]["even"]
        n_keys = float(row["mean_n_keys"] or 0)
        if v11 is None:
            score = 1e18
        else:
            score = float(v11)
            if even:
                score += 0.25 * max(float(v11) - float(even), 0.0)
        if score < float(best["score"]):
            best = {"score": score, "round": rnd, "row": row}
            save_role_net(run_dir / "role_net_best.pt", model, {"round": rnd, **ag})
            model = model.to(device)
            _write(run_dir / "best.json", best)
        note = (
            f"Last round {rnd}: keys={n_keys:.1f}, v11={_num(v11)} mm, "
            f"even={_num(even)} mm. Best round={best['round']}."
        )
        print(note, flush=True)
        _status_md(run_dir / "STATUS.md", history, cfg, note, baseline)

    print(json.dumps({"best": {"round": best.get("round"), "score": best.get("score")}}, indent=2))
    _status_md(
        run_dir / "STATUS.md",
        history,
        cfg,
        f"Finished. Best round={best.get('round')}.",
        baseline,
    )
    print(f"Wrote {run_dir}")


if __name__ == "__main__":
    main()
