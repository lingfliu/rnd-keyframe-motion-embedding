"""Hand roles: support, object interaction, or free.

Objects are not in the dump. Interaction is a fast approach then a held stop
that is not a weight-bearing support. That stop is what turns the hand into
an FK driver.
"""

from __future__ import annotations

import numpy as np

from kf_v9.effectors import ALL, HIP, ROLE_FREE, ROLE_INTERACT, ROLE_SUPPORT, as_xyz, effector_table


def _reach_pose(
    hand: np.ndarray,
    hip: np.ndarray,
    *,
    above_hip: float,
    reach_xy: float,
    below_hip: float,
) -> bool:
    """True if the hand is away from a hang-at-the-hip rest pose.

    Walking arm pauses sit beside the hip. A reach, phone-to-ear, or
    hand-to-mouth is higher, farther forward, or clearly below the hip.
    """
    rel_z = float(hand[2] - hip[2])
    xy = float(np.sqrt(np.sum((hand[:2] - hip[:2]) ** 2)))
    return rel_z > float(above_hip) or xy > float(reach_xy) or rel_z < -float(below_hip)


def hand_roles(
    x: np.ndarray,
    support: np.ndarray,
    *,
    v_approach: float = 32.0,
    v_soft: float = 20.0,
    v_hold: float = 10.0,
    v_leave: float = 16.0,
    lookback: int = 8,
    hold_len: int = 8,
    long_hold: int = 12,
    hold_radius: float = 30.0,
    above_hip: float = 80.0,
    reach_xy: float = 390.0,
    below_hip: float = 200.0,
    long_still: int = 20,
) -> np.ndarray:
    """``[T, 2]`` roles for left/right hand (``ROLE_*``). Support wins over interact.

    Fast approach then a short still, or any approach then a longer pinned still.
    Walking swing extrema are too short to count.
    """
    x = as_xyz(x)
    t = int(x.shape[0])
    roles = np.zeros((t, 2), dtype=np.int64)
    table = effector_table(x)
    hip = x[:, HIP, :]
    hand_cols = (ALL.index("l_hand"), ALL.index("r_hand"))
    names = ("l_hand", "r_hand")
    lb = max(int(lookback), 1)
    hold = max(int(hold_len), 1)
    long_h = max(int(long_hold), hold)
    still = max(int(long_still), long_h)
    rad = float(hold_radius)
    for h, (name, col) in enumerate(zip(names, hand_cols)):
        speed = table[name]["speed"]
        pos = table[name]["pos"]
        sup = support[:, col]
        interact = np.zeros(t, dtype=bool)
        k = 0
        while k < t:
            if sup[k]:
                k += 1
                continue
            past = speed[max(0, k - lb) : k]
            fast = past.size > 0 and float(past.max()) >= float(v_approach)
            soft = past.size > 0 and float(past.max()) >= float(v_soft)
            if (not soft) or speed[k] >= float(v_hold):
                k += 1
                continue
            end = k
            while end < t and (not sup[end]) and speed[end] < float(v_leave):
                drift = float(np.sqrt(np.sum((pos[end] - pos[k]) ** 2)))
                if drift > rad:
                    break
                end += 1
            dur = end - k
            pinned = bool(dur) and float(speed[k:end].max()) <= float(v_hold)
            timed = (fast and dur >= hold) or (soft and dur >= long_h)
            reached = _reach_pose(
                pos[k],
                hip[k],
                above_hip=above_hip,
                reach_xy=reach_xy,
                below_hip=below_hip,
            )
            ok = pinned and timed and (reached or dur >= still)
            if ok:
                interact[k:end] = True
                k = end
            else:
                k += 1
        for i in range(t):
            if sup[i]:
                roles[i, h] = ROLE_SUPPORT
            elif interact[i]:
                roles[i, h] = ROLE_INTERACT
            else:
                roles[i, h] = ROLE_FREE
    return roles


def role_switches(roles: np.ndarray, *, hold: int = 3) -> list[dict[str, object]]:
    """Hand role changes that persist. Support-related changes are still reported;
    the detector drops those that duplicate a support event."""
    r = np.asarray(roles, dtype=np.int64)
    t = int(r.shape[0])
    if t < 2:
        return []
    persist = max(int(hold), 1)
    names = ("l_hand", "r_hand")
    events: list[dict[str, object]] = []
    for h, name in enumerate(names):
        prev = int(r[0, h])
        k = 1
        while k < t:
            cur = int(r[k, h])
            if cur == prev:
                k += 1
                continue
            end = min(k + persist, t)
            if not np.all(r[k:end, h] == cur):
                k += 1
                continue
            events.append(
                {
                    "t": int(k),
                    "type": "hand_object" if cur == ROLE_INTERACT or prev == ROLE_INTERACT else "hand_role",
                    "part": "upper",
                    "effectors": [name],
                    "from_role": prev,
                    "to_role": cur,
                }
            )
            prev = cur
            k = end
    events.sort(key=lambda e: int(e["t"]))
    return events
