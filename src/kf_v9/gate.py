"""Keep a candidate only if the last key's driver model cannot explain it.

Mid-chain joints are ignored. Frozen support and a held interacting hand
must stay put; a free effector is rolled with vel/acc from the last key.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from kf_v9.effectors import (
    ALL,
    INDEX,
    ROLE_FREE,
    ROLE_INTERACT,
    ROLE_SUPPORT,
    as_xyz,
    extrapolate,
    state_at,
)


def snapshot(x: np.ndarray, t: int, support_row: np.ndarray, roles_row: np.ndarray) -> dict[str, Any]:
    x = as_xyz(x)
    t0 = int(np.clip(t, 0, x.shape[0] - 1))
    hands = {}
    for name, col in (("l_hand", 0), ("r_hand", 1)):
        hands[name] = {
            "role": int(roles_row[col]) if roles_row.size > col else ROLE_FREE,
            **state_at(x, t0, INDEX[name]),
        }
    feet = {}
    for name in ("r_foot", "l_foot", "r_knee", "l_knee"):
        feet[name] = {
            "support": bool(support_row[ALL.index(name)]),
            **state_at(x, t0, INDEX[name]),
        }
    return {"t": t0, "support": support_row.copy(), "hands": hands, "feet": feet}


def _pin_error(actual: np.ndarray, pinned: np.ndarray) -> float:
    d = np.asarray(actual, dtype=np.float64) - np.asarray(pinned, dtype=np.float64)
    return float(np.sqrt(np.sum(d * d)))


def explained_by_last(
    x: np.ndarray,
    cand: dict[str, Any],
    last: dict[str, Any] | None,
    *,
    pin_tol: float = 45.0,
    free_tol: float = 80.0,
) -> bool:
    """True if this candidate is only FK transition after ``last``."""
    if last is None:
        return False
    x = as_xyz(x)
    t = int(cand["t"])
    t0 = int(last["t"])
    if t <= t0:
        return True
    kind = str(cand.get("type", ""))
    part = str(cand.get("part", ""))

    if kind == "support":
        return False
    if kind in ("hand_object", "hand_role"):
        # Role change is a new driver unless it is a free wobble already
        # explained by the ballistic hand (should not happen for role flags).
        name = cand.get("effectors", [None])[0]
        if name in last["hands"] and last["hands"][name]["role"] == cand.get("to_role"):
            return True
        return False

    # Free-driver inflection: last key must still hit the hand.
    if kind == "driver_inflection":
        ok = True
        for name in cand.get("effectors", []):
            if name not in last["hands"]:
                continue
            st = last["hands"][name]
            if st["role"] != ROLE_FREE:
                return False
            pred = extrapolate(st["pos"], st["vel"], st["acc"], t - t0)
            err = _pin_error(x[t, INDEX[name]], pred)
            if err > float(free_tol):
                ok = False
        return ok

    # Mixed / unknown: require support row and free hands to match the model.
    if part in ("lower", "both"):
        for name, st in last["feet"].items():
            if not st["support"]:
                continue
            err = _pin_error(x[t, INDEX[name]], st["pos"])
            if err > float(pin_tol):
                return False
    if part in ("upper", "both"):
        for name, st in last["hands"].items():
            j = INDEX[name]
            if st["role"] == ROLE_SUPPORT or st["role"] == ROLE_INTERACT:
                if _pin_error(x[t, j], st["pos"]) > float(pin_tol):
                    return False
            elif st["role"] == ROLE_FREE:
                pred = extrapolate(st["pos"], st["vel"], st["acc"], t - t0)
                if _pin_error(x[t, j], pred) > float(free_tol):
                    return False
    return True


def follow_errors(
    x: np.ndarray,
    times: np.ndarray,
    support: np.ndarray,
    roles: np.ndarray,
    part: str,
    *,
    pin_tol: float = 45.0,
    free_tol: float = 80.0,
    pinned_only: bool = False,
) -> dict[str, float]:
    """How far effectors drift from the last key of ``part`` until the next key.

    Support / interacting hands stay pinned. Free hands roll with vel/acc.
    Mid-chain joints are ignored. This is a driver-follow check, not MPJPE.
    """
    x = as_xyz(x)
    t_end = int(x.shape[0])
    stamps = np.unique(np.asarray(times, dtype=np.int64))
    stamps = stamps[(stamps >= 0) & (stamps < t_end)]
    if stamps.size < 2:
        return {"mean": 0.0, "max": 0.0, "frac_explained": 1.0, "n_intervals": 0.0}
    means: list[float] = []
    maxes: list[float] = []
    n_ok = 0
    n_all = 0
    for t0, t1 in zip(stamps[:-1].tolist(), stamps[1:].tolist()):
        last = snapshot(x, int(t0), support[int(t0)], roles[int(t0)])
        errs: list[float] = []
        for t in range(int(t0) + 1, int(t1)):
            frame: list[float] = []
            if part in ("lower", "both"):
                for name, st in last["feet"].items():
                    if not st["support"]:
                        continue
                    frame.append(_pin_error(x[t, INDEX[name]], st["pos"]))
            if part in ("upper", "both"):
                for name, st in last["hands"].items():
                    j = INDEX[name]
                    if st["role"] in (ROLE_SUPPORT, ROLE_INTERACT):
                        frame.append(_pin_error(x[t, j], st["pos"]))
                    elif st["role"] == ROLE_FREE and not pinned_only:
                        dt = t - int(t0)
                        acc = st["acc"] if dt <= 8 else np.zeros(3, dtype=np.float64)
                        pred = extrapolate(st["pos"], st["vel"], acc, dt)
                        frame.append(_pin_error(x[t, j], pred))
            if not frame:
                continue
            err = float(max(frame))
            errs.append(err)
            n_all += 1
            tol = float(pin_tol) if part == "lower" else float(free_tol)
            if err <= tol:
                n_ok += 1
        if errs:
            means.append(float(np.mean(errs)))
            maxes.append(float(np.max(errs)))
    return {
        "mean": float(np.mean(means)) if means else 0.0,
        "max": float(np.mean(maxes)) if maxes else 0.0,
        "frac_explained": float(n_ok / n_all) if n_all else 1.0,
        "n_intervals": float(len(means)),
    }
