"""Support set with hysteresis. A contact must stay on/off; no chatter."""

from __future__ import annotations

import numpy as np

from kf_v9.effectors import (
    ALL,
    HEIGHT_AXIS,
    HIP,
    INDEX,
    PART,
    as_xyz,
    effector_table,
    ground_height,
    joint_height,
)


def _joint_floor(height: np.ndarray, *, q: float) -> float:
    h = np.asarray(height, dtype=np.float64).reshape(-1)
    if h.size == 0:
        return 0.0
    return float(np.percentile(h, q))


def _hand_bearing(
    height: np.ndarray,
    hip: np.ndarray,
    ground: float,
    *,
    floor_margin: float,
    chair_margin: float,
    below_hip: float,
) -> np.ndarray:
    """Load-bearing hand: on the floor / a low seat, not a walking arm at hip height.

    Walking hands sit near the hip, hundreds of millimetres above the floor.
    Sitting hands rest on the thighs or a chair, close to the floor after the
    hip has dropped. A high table is hand–object interaction, not support.
    """
    h = np.asarray(height, dtype=np.float64)
    hip_z = np.asarray(hip, dtype=np.float64)
    near_floor = h < (float(ground) + float(floor_margin))
    on_seat = (h < (hip_z - float(below_hip))) & (h < (float(ground) + float(chair_margin)))
    return near_floor | on_seat


def _hysteresis(want_on: np.ndarray, want_off: np.ndarray, *, persist_on: int, persist_off: int) -> np.ndarray:
    t = int(want_on.shape[0])
    flags = np.zeros(t, dtype=bool)
    state = False
    pending = 0
    n_on = max(int(persist_on), 1)
    n_off = max(int(persist_off), 1)
    for k in range(t):
        if not state:
            if bool(want_on[k]):
                pending += 1
                if pending >= n_on:
                    state = True
                    pending = 0
            else:
                pending = 0
        elif bool(want_off[k]):
            pending += 1
            if pending >= n_off:
                state = False
                pending = 0
        else:
            pending = 0
        flags[k] = state
    return flags


def support_flags(
    x: np.ndarray,
    *,
    v_on: float = 22.0,
    v_off: float = 36.0,
    foot_h_on: float = 40.0,
    foot_h_off: float = 70.0,
    knee_h_on: float = 85.0,
    knee_h_off: float = 130.0,
    hand_v_on: float = 16.0,
    hand_v_off: float = 28.0,
    hand_floor_margin: float = 220.0,
    hand_chair_margin: float = 380.0,
    hand_below_hip: float = 80.0,
    persist_on: int = 2,
    persist_off: int = 2,
    hand_persist_on: int = 8,
    hand_persist_off: int = 5,
    floor_q: float = 8.0,
) -> np.ndarray:
    """``[T, 6]`` bool in ``ALL`` order: r_foot, l_foot, r_knee, l_knee, l_hand, r_hand.

    Each foot uses its own low percentile as the floor so a systematically
    higher ankle can still plant. Hands are support only when they bear
    weight near the floor or a low seat, not when they swing beside the hip.
    """
    x = as_xyz(x)
    t = int(x.shape[0])
    table = effector_table(x)
    ground = ground_height(x, q=floor_q)
    hip = joint_height(x, HIP)
    flags = np.zeros((t, len(ALL)), dtype=bool)
    if t == 0:
        return flags
    for i, name in enumerate(ALL):
        speed = table[name]["speed"]
        height = table[name]["height"]
        if name.endswith("foot"):
            floor = _joint_floor(height, q=floor_q)
            want_on = (height < (floor + float(foot_h_on))) & (speed < float(v_on))
            want_off = (height > (floor + float(foot_h_off))) | (speed > float(v_off))
            flags[:, i] = _hysteresis(want_on, want_off, persist_on=persist_on, persist_off=persist_off)
        elif name.endswith("knee"):
            want_on = (height < (ground + float(knee_h_on))) & (speed < float(v_on))
            want_off = (height > (ground + float(knee_h_off))) | (speed > float(v_off))
            flags[:, i] = _hysteresis(want_on, want_off, persist_on=persist_on, persist_off=persist_off)
        else:
            bearing = _hand_bearing(
                height,
                hip,
                ground,
                floor_margin=hand_floor_margin,
                chair_margin=hand_chair_margin,
                below_hip=hand_below_hip,
            )
            want_on = bearing & (speed < float(hand_v_on))
            want_off = (~bearing) | (speed > float(hand_v_off))
            flags[:, i] = _hysteresis(
                want_on, want_off, persist_on=hand_persist_on, persist_off=hand_persist_off
            )
    return flags


def debounce_switches(flags: np.ndarray, *, hold: int = 3) -> list[dict[str, object]]:
    """Support-set changes that persist ``hold`` frames. Time is the first new frame."""
    s = np.asarray(flags, dtype=bool)
    t = int(s.shape[0])
    if t < 2:
        return []
    persist = max(int(hold), 1)
    events: list[dict[str, object]] = []
    prev = s[0].copy()
    k = 1
    while k < t:
        if np.array_equal(s[k], prev):
            k += 1
            continue
        nxt = s[k]
        end = min(k + persist, t)
        if not np.all(np.all(s[k:end] == nxt, axis=1)):
            k += 1
            continue
        changed = [ALL[i] for i in range(len(ALL)) if bool(nxt[i]) != bool(prev[i])]
        entering = [n for n in changed if bool(nxt[ALL.index(n)])]
        leaving = [n for n in changed if not bool(nxt[ALL.index(n)])]
        part = "lower"
        if all(PART[n] == "upper" for n in changed):
            part = "upper"
        elif any(PART[n] == "upper" for n in changed) and any(PART[n] == "lower" for n in changed):
            part = "both"
        events.append(
            {
                "t": int(k),
                "type": "support",
                "part": part,
                "entering": entering,
                "leaving": leaving,
                "effectors": changed,
            }
        )
        prev = nxt.copy()
        k = end
    return events


def _off_interval(flags: np.ndarray, col: int, t: int, *, entering: bool) -> tuple[int, int]:
    n = int(flags.shape[0])
    if entering:
        s = int(t) - 1
        while s >= 0 and not bool(flags[s, col]):
            s -= 1
        return s + 1, int(t)
    e = int(t)
    while e < n and not bool(flags[e, col]):
        e += 1
    return int(t), e


def significant_support_events(
    x: np.ndarray,
    flags: np.ndarray,
    events: list[dict[str, object]],
    *,
    min_swing: float = 90.0,
    floor_q: float = 8.0,
) -> list[dict[str, object]]:
    """Drop foot rocks that never leave the floor. Knees and hands are kept.

    A foot on/off counts only if its airborne interval rises ``min_swing``
    millimetres above that foot's own low percentile. In-place weight shifts
    in Discussion / Waiting stay below that; walking swings do not.
    """
    x = as_xyz(x)
    s = np.asarray(flags, dtype=bool)
    floors = {}
    for name in ("r_foot", "l_foot"):
        floors[name] = float(np.percentile(x[:, INDEX[name], HEIGHT_AXIS], floor_q))
    out: list[dict[str, object]] = []
    for ev in events:
        extras_e = [n for n in ev.get("entering", []) if not str(n).endswith("foot")]
        extras_l = [n for n in ev.get("leaving", []) if not str(n).endswith("foot")]
        entering = extras_e + [
            n
            for n in ev.get("entering", [])
            if str(n).endswith("foot") and _foot_swung(x, s, n, int(ev["t"]), True, floors, min_swing)
        ]
        leaving = extras_l + [
            n
            for n in ev.get("leaving", [])
            if str(n).endswith("foot") and _foot_swung(x, s, n, int(ev["t"]), False, floors, min_swing)
        ]
        changed = [n for n in ev.get("effectors", []) if n in entering or n in leaving]
        if not changed:
            continue
        part = "lower"
        if changed and all(PART[n] == "upper" for n in changed):
            part = "upper"
        elif any(PART[n] == "upper" for n in changed) and any(PART[n] == "lower" for n in changed):
            part = "both"
        out.append(
            {
                **ev,
                "part": part,
                "entering": entering,
                "leaving": leaving,
                "effectors": changed,
            }
        )
    return out


def _foot_swung(
    x: np.ndarray,
    flags: np.ndarray,
    name: str,
    t: int,
    entering: bool,
    floors: dict[str, float],
    min_swing: float,
) -> bool:
    if not str(name).endswith("foot"):
        return True
    col = ALL.index(name)
    a, b = _off_interval(flags, col, t, entering=entering)
    if b <= a:
        return False
    peak = float(np.max(x[a:b, INDEX[name], HEIGHT_AXIS]))
    return peak >= floors[name] + float(min_swing)


def support_set_names(row: np.ndarray) -> tuple[str, ...]:
    return tuple(ALL[i] for i, bit in enumerate(row.tolist()) if bit)
