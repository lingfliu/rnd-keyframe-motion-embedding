"""FK-dynamics keyframe detection.

Candidates come from support switches, hand–object role changes, and free
hand heading breaks. A candidate is kept only when the last key of that
body part cannot explain it. Mid-chain residual is never a reason to add
a key. Frames 0..anchor_end are the initial pose/vel/acc reference.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from kf_v9.effectors import ROLE_SUPPORT, as_xyz
from kf_v9.gate import explained_by_last, snapshot
from kf_v9.inflect import free_inflections
from kf_v9.roles import hand_roles, role_switches
from kf_v9.support import debounce_switches, significant_support_events, support_flags


def _anchors(length: int, anchor_end: int) -> np.ndarray:
    t = int(length)
    last = min(max(int(anchor_end), -1), t - 1)
    if last < 0 or t <= 0:
        return np.zeros((0,), dtype=np.int64)
    return np.arange(last + 1, dtype=np.int64)


def _split_support_event(ev: dict[str, Any]) -> list[dict[str, Any]]:
    """A mixed support change becomes one lower and/or one upper event."""
    part = str(ev.get("part", "lower"))
    if part != "both":
        return [ev]
    lower_e = [n for n in ev.get("effectors", []) if n.endswith("foot") or n.endswith("knee")]
    upper_e = [n for n in ev.get("effectors", []) if n.endswith("hand")]
    out: list[dict[str, Any]] = []
    if lower_e:
        out.append({**ev, "part": "lower", "effectors": lower_e})
    if upper_e:
        out.append({**ev, "part": "upper", "effectors": upper_e})
    return out


def extract_keys(
    x: np.ndarray,
    *,
    anchor_end: int = 2,
    support_hold: int = 3,
    role_hold: int = 3,
    min_gap_lower: int = 5,
    min_gap_upper: int = 8,
    min_turn_deg: float = 40.0,
    min_free_speed: float = 16.0,
    min_swing: float = 90.0,
    pin_tol: float = 45.0,
    free_tol: float = 80.0,
    include_end_anchor: bool = True,
) -> dict[str, Any]:
    """Detect keys on ``x`` of shape ``[T, J, 3]``.

    ``keys`` is the union used as the timeline (anchors + accepted events).
    ``events`` are the accepted dynamics breaks only.
    """
    x = as_xyz(x)
    t = int(x.shape[0])
    support = support_flags(x)
    roles = hand_roles(x, support)
    raw: list[dict[str, Any]] = []
    for ev in significant_support_events(
        x, support, debounce_switches(support, hold=support_hold), min_swing=min_swing
    ):
        raw.extend(_split_support_event(ev))
    for ev in role_switches(roles, hold=role_hold):
        to_role = int(ev.get("to_role", -1))
        from_role = int(ev.get("from_role", -1))
        # Support enter/leave is already a support event. Keep only free ↔ interact.
        if to_role == ROLE_SUPPORT or from_role == ROLE_SUPPORT:
            continue
        raw.append(ev)
    raw.extend(
        free_inflections(
            x,
            roles,
            min_turn_deg=min_turn_deg,
            min_speed=min_free_speed,
            min_gap=min_gap_upper,
        )
    )
    raw.sort(key=lambda e: (int(e["t"]), str(e["type"])))

    last: dict[str, dict[str, Any] | None] = {"lower": None, "upper": None}
    accepted: list[dict[str, Any]] = []
    last_t = {"lower": -10**9, "upper": -10**9}
    gaps = {"lower": int(min_gap_lower), "upper": int(min_gap_upper)}

    start = _anchors(t, anchor_end)
    if start.size:
        t0 = int(start[-1])
        snap0 = snapshot(x, t0, support[t0], roles[t0])
        last["lower"] = snap0
        last["upper"] = snap0
        last_t["lower"] = t0
        last_t["upper"] = t0

    for ev in raw:
        tt = int(ev["t"])
        if tt < 2 or tt >= t:
            continue
        part = str(ev.get("part", "lower"))
        if part == "both":
            parts = ("lower", "upper")
        else:
            parts = (part,)
        keep = False
        for p in parts:
            if tt - last_t[p] < gaps[p]:
                continue
            if explained_by_last(x, ev, last[p], pin_tol=pin_tol, free_tol=free_tol):
                continue
            snap = snapshot(x, tt, support[tt], roles[tt])
            last[p] = snap
            last_t[p] = tt
            keep = True
        if keep:
            accepted.append(ev)

    event_times = np.asarray(sorted({int(e["t"]) for e in accepted}), dtype=np.int64)
    lower_times = np.asarray(
        sorted({int(e["t"]) for e in accepted if str(e.get("part")) in ("lower", "both")}),
        dtype=np.int64,
    )
    upper_times = np.asarray(
        sorted({int(e["t"]) for e in accepted if str(e.get("part")) in ("upper", "both")}),
        dtype=np.int64,
    )
    keys = start.copy()
    if include_end_anchor and t > 0:
        end = np.int64(t - 1)
        if end not in keys:
            keys = np.append(keys, end)
    if event_times.size:
        keys = np.unique(np.concatenate([keys, event_times]))
    return {
        "keys": keys.astype(np.int64),
        "n_keys": int(keys.size),
        "anchors": start,
        "events": accepted,
        "event_times": event_times,
        "keys_lower": lower_times,
        "keys_upper": upper_times,
        "n_lower": int(lower_times.size),
        "n_upper": int(upper_times.size),
        "n_support": int(sum(1 for e in accepted if e["type"] == "support")),
        "n_knee": int(
            sum(
                1
                for e in accepted
                if e["type"] == "support"
                and any(str(n).endswith("knee") for n in e.get("effectors", []))
            )
        ),
        "n_hand_object": int(sum(1 for e in accepted if e["type"] == "hand_object")),
        "n_inflect": int(sum(1 for e in accepted if e["type"] == "driver_inflection")),
        "support": support,
        "hand_roles": roles,
    }
