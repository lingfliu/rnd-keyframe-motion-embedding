"""Detect / train / val loop. Detection knobs stay fixed; only the encoder iterates.

    PYTHONPATH=src python -u -m kf_v10.overnight --max-rounds 10 --run-dir runs/kf_v10/iter10
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from kf_v8.labels import load_split_clips
from kf_v10.encode import D_MAX, D_MIN, FEAT_WINDOW, save_encoder
from kf_v10.run import evaluate_split
from kf_v10.train import default_detect_kw, default_loss_kw, resolve_device, run_detect_rounds


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="kf_v10 encoder iteration loop.")
    p.add_argument("--data-root", type=str, default="runs/human36m_xyz")
    p.add_argument("--run-dir", type=str, default="runs/kf_v10/iter10")
    p.add_argument("--hours", type=float, default=12.0)
    p.add_argument("--max-rounds", type=int, default=10)
    p.add_argument("--max-train-clips", type=int, default=0)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def _utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def _status_md(path: Path, rows: list[dict], cfg: dict, note: str) -> None:
    lines = [
        "# kf_v10 encoder iteration",
        "",
        f"Updated: `{_utc()}`",
        "",
        note,
        "",
        "## Current config",
        "",
        "```json",
        json.dumps(cfg, indent=2),
        "```",
        "",
        "## Rounds",
        "",
        "| round | events | residual | role | mean d L/U | v10 res | even res | random res |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        pb = r.get("playback", {})
        lines.append(
            "| {rnd} | {ev:.1f} | {rs:.1f} | {role:.1f} | {dl:.1f}/{du:.1f} | {v10:.1f} | {even:.1f} | {rndm:.1f} |".format(
                rnd=r.get("round"),
                ev=float(r.get("mean_n_events", 0) or 0),
                rs=float(r.get("mean_n_residual", 0) or 0),
                role=float(r.get("mean_n_role", 0) or 0),
                dl=float(r.get("mean_d_lower", 0) or 0),
                du=float(r.get("mean_d_upper", 0) or 0),
                v10=float(pb.get("v10", 0) or 0),
                even=float(pb.get("even", 0) or 0),
                rndm=float(pb.get("random", 0) or 0),
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root).expanduser().resolve()
    run_dir = Path(args.run_dir).expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(str(args.device))
    deadline = time.time() + float(args.hours) * 3600.0
    train_clips = load_split_clips(data_root, "train")
    if int(args.max_train_clips) > 0:
        train_clips = train_clips[: int(args.max_train_clips)]

    cfg = {
        "detect": default_detect_kw(),
        "loss": default_loss_kw(),
        "train": {"epochs": 20, "batch_size": 256, "lr": 1e-3, "detect_rounds": 1},
    }
    encoder = None
    history: list[dict] = []
    best: dict = {"score": 1e18, "round": None}
    start_rnd = 1
    if args.resume:
        prev = json.loads((run_dir / "history.json").read_text(encoding="utf-8")) if (run_dir / "history.json").exists() else {}
        history = list(prev.get("rounds") or [])
        if (run_dir / "best.json").exists():
            best = json.loads((run_dir / "best.json").read_text(encoding="utf-8"))
        ckpt = run_dir / "encoder_best.pt"
        if not ckpt.exists():
            ckpt = run_dir / "encoder.pt"
        if ckpt.exists():
            from kf_v10.encode import load_encoder

            encoder = load_encoder(ckpt, device=device)
        start_rnd = (max(int(r["round"]) for r in history) + 1) if history else 1

    banner = (
        f"iter start utc={_utc()} device={device} "
        f"rounds={args.max_rounds} train_clips={len(train_clips)} resume={bool(args.resume)} start_round={start_rnd}"
    )
    print(banner, flush=True)
    _write(run_dir / "config.json", {"start": banner, "cfg": cfg})
    _status_md(run_dir / "STATUS.md", history, cfg, banner)

    end_rnd = start_rnd + int(args.max_rounds) - 1
    for rnd in range(start_rnd, end_rnd + 1):
        if time.time() >= deadline:
            print("deadline reached", flush=True)
            break
        print(f"\n===== round {rnd} =====", flush=True)
        t0 = time.time()
        encoder = run_detect_rounds(
            train_clips,
            detect_kw=cfg["detect"],
            epochs=int(cfg["train"]["epochs"]),
            batch_size=int(cfg["train"]["batch_size"]),
            lr=float(cfg["train"]["lr"]),
            device=device,
            detect_rounds=int(cfg["train"]["detect_rounds"]),
            loss_kw=cfg["loss"],
            encoder=encoder,
        )
        ckpt = run_dir / "encoder.pt"
        save_encoder(
            ckpt,
            encoder,
            {"window": FEAT_WINDOW, "round": rnd, "detect": cfg["detect"], "loss": cfg["loss"]},
        )
        encoder = encoder.to(device)
        print(f"val after round {rnd}", flush=True)
        payload = evaluate_split(
            data_root=data_root,
            split="val",
            extract_kw=cfg["detect"],
            encoder=encoder,
            device=device,
            num_plots=8 if rnd == 1 or rnd % 5 == 0 else 0,
            max_clips=0,
        )
        summary = payload["summary"]
        rnd_dir = run_dir / f"round_{rnd:02d}"
        rnd_dir.mkdir(parents=True, exist_ok=True)
        _write(rnd_dir / "metrics.json", summary)
        if payload["examples"]:
            from kf_v10.run import _plot_examples

            _plot_examples(rnd_dir / "plots", payload["examples"])
        pb = (summary.get("playback") or {}).get("methods") or {}
        row = {
            "round": rnd,
            "utc": _utc(),
            "seconds": time.time() - t0,
            "cfg": deepcopy(cfg),
            "mean_n_events": summary.get("mean_n_events"),
            "mean_n_residual": summary.get("mean_n_residual"),
            "mean_n_role": summary.get("mean_n_role"),
            "mean_n_lower": summary.get("mean_n_lower"),
            "mean_n_upper": summary.get("mean_n_upper"),
            "mean_d_lower": summary.get("mean_d_lower"),
            "mean_d_upper": summary.get("mean_d_upper"),
            "mean_frac_spine_driver": summary.get("mean_frac_spine_driver"),
            "mean_frac_hand_constraint": summary.get("mean_frac_hand_constraint"),
            "playback": {
                "v10": (pb.get("v10") or {}).get("driver_residual"),
                "even": (pb.get("even") or {}).get("driver_residual"),
                "random": (pb.get("random") or {}).get("driver_residual"),
            },
        }
        history.append(row)
        _append_jsonl(run_dir / "history.jsonl", row)
        _write(run_dir / "history.json", {"rounds": history})
        (run_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

        v10 = float(row["playback"]["v10"] or 1e9)
        n_ev = float(row["mean_n_events"] or 1e9)
        even = float(row["playback"]["even"] or 1e9)
        score = v10 + 0.12 * max(n_ev - 80.0, 0.0)
        if even > 0:
            score += 0.25 * max(v10 - even, 0.0)
        if score < float(best["score"]):
            best = {"score": score, "round": rnd, "row": row}
            save_encoder(run_dir / "encoder_best.pt", encoder, {"round": rnd, **cfg["detect"]})
            encoder = encoder.to(device)
            _write(run_dir / "best.json", best)

        note = f"Last round {rnd}: events={n_ev:.1f}, v10={v10:.1f} mm, even={even:.1f}. Best round={best['round']}."
        print(note, flush=True)
        _status_md(run_dir / "STATUS.md", history, cfg, note)
        remaining = deadline - time.time()
        print(f"remaining_hours={remaining / 3600.0:.2f}", flush=True)

    print(f"done utc={_utc()} best={best}", flush=True)
    _status_md(run_dir / "STATUS.md", history, cfg, f"Finished. Best round={best.get('round')}.")


if __name__ == "__main__":
    main()
