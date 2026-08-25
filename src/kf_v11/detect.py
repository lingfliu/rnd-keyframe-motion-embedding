"""Detect keys: support change, concentrated residual, or a new driver joint."""

from __future__ import annotations

from typing import Any

import numpy as np

from kf_v9.effectors import ground_height
from kf_v10.skeleton import FEET, NAMES
from kf_v11.angles import kinematics_angle
from kf_v11.classify import infer_roles, roles_sequence_from_net, support_changed
from kf_v11.entropy import concentrated, joint_entropy
from kf_v11.residual import leftover_driver_joints, drop_expired, event_payload, residual_from, snapshot


def extract_keys(
    x: np.ndarray,
    *,
    eps: float = 80.0,
    min_gap: int = 6,
    v_pin: float = 20.0,
    v_release: float = 34.0,
    omega_min: float = 0.018,
    max_drivers: int = 4,
    d_min: float = 8.0,
    d_max: float = 40.0,
    driver_scale: float = 0.4,
    use_entropy: bool = True,
    entropy_frac: float = 0.85,
    role_net: object | None = None,
    device: str = "cpu",
    **_ignored: object,
) -> dict[str, Any]:
    """Detect on xyz [T,17,3]. Frame 0 is the start pose (only forced key)."""
    kin = kinematics_angle(x)
    x = kin["xyz"]
    xyz_vel = kin["xyz_vel"]
    ang_vel = kin["ang_vel"]
    ang_acc = kin["ang_acc"]
    t_end = int(x.shape[0])
    floor = float(ground_height(x))
    role_kw = {
        "v_pin": v_pin,
        "v_release": v_release,
        "omega_min": omega_min,
        "max_drivers": max_drivers,
        "role_net": None,
        "device": device,
        "kin": kin,
    }
    if role_net is not None:
        role_kw["role_seq"] = roles_sequence_from_net(
            x,
            role_net=role_net,
            device=device,
            kin=kin,
            floor=floor,
        )
    if t_end <= 0:
        return {
            "keys": np.zeros((0,), dtype=np.int64),
            "n_keys": 0,
            "events": [],
            "n_events": 0,
            "n_support": 0,
            "n_residual": 0,
            "n_driver_onset": 0,
            "theta": kin["theta"],
            "ang_vel": ang_vel,
            "ang_acc": ang_acc,
        }

    state = snapshot(
        x,
        xyz_vel,
        ang_vel,
        ang_acc,
        0,
        floor=floor,
        prev_support=None,
        prev_drivers=None,
        d_min=d_min,
        d_max=d_max,
        **role_kw,
    )
    keys = [0]
    meta = [
        event_payload(state, reason="anchor", err_mm=0.0, entropy=0.0),
    ]
    t_k = 0
    while t_k < t_end - 1:
        drop_expired(state, t_k)
        comb, joint_err = residual_from(x, state, driver_scale=driver_scale)
        added = False
        for i in range(int(comb.size)):
            t = t_k + 1 + i
            if t - t_k < int(min_gap):
                continue
            now = infer_roles(
                x,
                xyz_vel,
                t,
                floor=floor,
                prev_c=state.support,
                **role_kw,
            )
            err_f = float(comb[i])
            ent = joint_entropy(joint_err[i])
            struct = (
                concentrated(joint_err[i], eps_mm=eps, entropy_frac=entropy_frac)
                if use_entropy
                else True
            )
            changed = support_changed(state.roles, now)
            planted = bool(np.any(x[t, list(FEET), 2] <= floor + 90.0))
            leftover = leftover_driver_joints(
                joint_err[i],
                state.support,
                state.drivers,
                planted=planted,
                max_drivers=int(max_drivers),
                eps=float(eps),
            )
            residual_hit = err_f > float(eps) and struct
            if changed or residual_hit:
                reason = "support" if changed else "residual"
                refresh = set(leftover) if residual_hit else set()
                state = snapshot(
                    x,
                    xyz_vel,
                    ang_vel,
                    ang_acc,
                    t,
                    floor=floor,
                    prev_support=state.support,
                    prev_drivers=state.drivers,
                    d_min=d_min,
                    d_max=d_max,
                    refresh=refresh,
                    **role_kw,
                )
                keys.append(t)
                meta.append(event_payload(state, reason=reason, err_mm=err_f, entropy=ent))
                t_k = t
                added = True
                break
        if not added:
            break

    key_arr = np.asarray(keys, dtype=np.int64)
    events = [m for m in meta if m["reason"] != "anchor"]
    durs: list[float] = []
    for m in meta:
        for d in m.get("drivers") or []:
            if int(d["t0"]) == int(m["t"]):
                durs.append(float(d["d"]))
    return {
        "keys": key_arr,
        "n_keys": int(key_arr.size),
        "events": events,
        "timeline": meta,
        "n_events": int(len(events)),
        "n_support": int(sum(1 for e in events if e["reason"] == "support")),
        "n_residual": int(sum(1 for e in events if e["reason"] == "residual")),
        "n_driver_onset": int(sum(1 for e in events if e["reason"] == "driver_onset")),
        "mean_d": float(np.mean(durs)) if durs else 0.0,
        "median_d": float(np.median(durs)) if durs else 0.0,
        "n_duration": int(len(durs)),
        "floor": floor,
        "theta": kin["theta"],
        "ang_vel": ang_vel,
        "ang_acc": ang_acc,
        "xyz_vel": xyz_vel,
        "names": list(NAMES),
        "anchors": np.asarray([0], dtype=np.int64),
    }
