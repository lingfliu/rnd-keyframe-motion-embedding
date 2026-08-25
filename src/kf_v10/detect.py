"""Role-aware bounded-drive detection: residual or (C,D) set change."""

from __future__ import annotations

from typing import Any

import numpy as np

from kf_v10.residual import kinematics, residual_from, snapshot
from kf_v10.roles import infer_roles, roles_changed
from kf_v10.skeleton import LOWER, UPPER, part_of
from kf_v9.effectors import ground_height


def _anchors(length: int, anchor_end: int) -> np.ndarray:
    t = int(length)
    last = min(max(int(anchor_end), 0), t - 1)
    if t <= 0:
        return np.zeros((0,), dtype=np.int64)
    return np.arange(last + 1, dtype=np.int64)


def _snap_kwargs(kw: dict[str, Any]) -> dict[str, Any]:
    out = {
        "v_pin": float(kw["v_pin"]),
        "v_release": float(kw["v_release"]),
        "omega_min": float(kw["omega_min"]),
        "max_drivers": int(kw["max_drivers"]),
        "d_min": float(kw["d_min"]),
        "d_max": float(kw["d_max"]),
        "g": float(kw["g"]),
    }
    if kw.get("encoder") is not None:
        out["encoder"] = kw["encoder"]
        out["device"] = str(kw.get("device", "cpu"))
    return out


def extract_keys(
    x: np.ndarray,
    *,
    anchor_end: int = 2,
    eps: float = 80.0,
    min_gap: int = 6,
    v_pin: float = 20.0,
    v_release: float = 34.0,
    omega_min: float = 0.018,
    max_drivers: int = 4,
    d_min: float = 8.0,
    d_max: float = 40.0,
    g: float = -63.0,
    driver_scale: float = 0.4,
    include_end_anchor: bool = False,
    encoder: object | None = None,
    device: str = "cpu",
    eps_lower: float | None = None,
    eps_upper: float | None = None,
    d_prior: float | None = None,
    **_ignored: object,
) -> dict[str, Any]:
    """Detect keys on full clip [T,J,3]. Encoder fills unidentifiable driver d."""
    del d_prior
    if eps_lower is not None or eps_upper is not None:
        lo = float(eps if eps_lower is None else eps_lower)
        hi = float(eps if eps_upper is None else eps_upper)
        eps = 0.5 * (lo + hi)
    x, vel, acc = kinematics(x)
    t_end = int(x.shape[0])
    floor = ground_height(x)
    kw = {
        "v_pin": v_pin,
        "v_release": v_release,
        "omega_min": omega_min,
        "max_drivers": max_drivers,
        "d_min": d_min,
        "d_max": d_max,
        "g": g,
        "driver_scale": driver_scale,
        "encoder": encoder,
        "device": device,
    }
    start = int(min(max(int(anchor_end), 0), max(t_end - 1, 0)))
    if t_end <= 0:
        return {
            "keys": np.zeros((0,), dtype=np.int64),
            "n_keys": 0,
            "keys_lower": np.zeros((0,), dtype=np.int64),
            "keys_upper": np.zeros((0,), dtype=np.int64),
            "n_lower": 0,
            "n_upper": 0,
            "events": [],
            "n_events": 0,
            "event_times": np.zeros((0,), dtype=np.int64),
            "anchors": np.zeros((0,), dtype=np.int64),
            "mean_d_lower": d_min,
            "mean_d_upper": d_min,
            "mean_n_c": 0.0,
            "mean_n_d": 0.0,
        }

    state = snapshot(x, vel, acc, start, floor=floor, prev_c=None, **_snap_kwargs({**kw}))
    keys = [start]
    meta = [
        {
            "t": start,
            "d": state["d"].copy(),
            "reason": "anchor",
            "part": "both",
            "joints_c": state["joints_c"],
            "joints_d": state["joints_d"],
            "n_c": state["n_c"],
            "n_d": state["n_d"],
            "err_mm": 0.0,
        }
    ]
    t_k = start
    while t_k < t_end - 1:
        err_all = residual_from(x, state, driver_scale=float(kw["driver_scale"]))
        added = False
        for i, err in enumerate(err_all.tolist()):
            t = t_k + 1 + i
            if t - t_k < int(min_gap):
                continue
            now = infer_roles(
                x,
                vel,
                t,
                floor=floor,
                v_pin=v_pin,
                v_release=v_release,
                omega_min=omega_min,
                max_drivers=max_drivers,
                prev_c=state["C"],
            )
            err_f = float(err)
            changed = roles_changed(state, now, residual=err_f, eps=eps)
            if err_f > float(eps) or changed:
                reason = "residual" if err_f > float(eps) else "role"
                state = snapshot(
                    x, vel, acc, t, floor=floor, prev_c=now["C"], **_snap_kwargs(kw)
                )
                active = np.flatnonzero(state["C"] | state["D"]).tolist()
                part = "both"
                if active and all(part_of(j) == "lower" for j in active):
                    part = "lower"
                elif active and all(part_of(j) == "upper" for j in active):
                    part = "upper"
                keys.append(t)
                meta.append(
                    {
                        "t": t,
                        "d": state["d"].copy(),
                        "reason": reason,
                        "part": part,
                        "joints_c": state["joints_c"],
                        "joints_d": state["joints_d"],
                        "n_c": state["n_c"],
                        "n_d": state["n_d"],
                        "err_mm": err_f,
                        "dt": t - t_k,
                    }
                )
                t_k = t
                added = True
                break
        if not added:
            break

    anchors = _anchors(t_end, anchor_end)
    key_arr = np.asarray(keys, dtype=np.int64)
    if include_end_anchor and t_end > 0:
        end = np.int64(t_end - 1)
        if int(end) not in key_arr.tolist():
            key_arr = np.unique(np.append(key_arr, end))
    events = [m for m in meta if m["reason"] not in {"anchor"}]
    lower_t = [int(m["t"]) for m in events if m["part"] in ("lower", "both")]
    upper_t = [int(m["t"]) for m in events if m["part"] in ("upper", "both")]
    d_lo: list[float] = []
    d_up: list[float] = []
    for m in meta:
        dd = np.asarray(m["d"], dtype=np.float64)
        d_lo.extend(dd[list(LOWER)].tolist())
        d_up.extend(dd[list(UPPER)].tolist())
    d_lo = [v for v in d_lo if v > 0]
    d_up = [v for v in d_up if v > 0]
    slim_events = []
    for m in events:
        slim_events.append(
            {
                "t": int(m["t"]),
                "reason": str(m["reason"]),
                "part": str(m["part"]),
                "joints_c": list(m["joints_c"]),
                "joints_d": list(m["joints_d"]),
                "n_c": int(m["n_c"]),
                "n_d": int(m["n_d"]),
                "err_mm": float(m["err_mm"]),
                "d_mean": float(np.mean(m["d"][np.asarray(m["d"]) > 0])) if np.any(m["d"] > 0) else 0.0,
            }
        )
    return {
        "keys": key_arr,
        "n_keys": int(key_arr.size),
        "anchors": anchors,
        "keys_lower": np.asarray(sorted(set(lower_t)), dtype=np.int64),
        "keys_upper": np.asarray(sorted(set(upper_t)), dtype=np.int64),
        "n_lower": int(len(set(lower_t))),
        "n_upper": int(len(set(upper_t))),
        "event_times": np.asarray(sorted({int(e["t"]) for e in slim_events}), dtype=np.int64),
        "events": slim_events,
        "n_events": int(len(slim_events)),
        "n_residual": int(sum(1 for e in slim_events if e["reason"] == "residual")),
        "n_role": int(sum(1 for e in slim_events if e["reason"] == "role")),
        "mean_d_lower": float(np.mean(d_lo)) if d_lo else float(d_min),
        "mean_d_upper": float(np.mean(d_up)) if d_up else float(d_min),
        "mean_n_c": float(np.mean([m["n_c"] for m in meta])) if meta else 0.0,
        "mean_n_d": float(np.mean([m["n_d"] for m in meta])) if meta else 0.0,
        "frac_spine_driver": float(
            np.mean([any(n in ("spine", "thorax", "neck") for n in m["joints_d"]) for m in events])
        )
        if events
        else 0.0,
        "frac_hand_constraint": float(
            np.mean([any(n in ("l_wrist", "r_wrist") for n in m["joints_c"]) for m in events])
        )
        if events
        else 0.0,
        "floor": float(floor),
    }
