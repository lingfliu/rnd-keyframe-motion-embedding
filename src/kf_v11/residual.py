"""Independent per-joint driver residual. Support pin is shared; durations are not."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np

from kf_v10.drive import CONTACT_LEAVES
from kf_v10.roles import omega_vectors
from kf_v10.skeleton import CHILDREN, N_JOINTS, NAMES
from kf_v11.angles import duration_from_angle
from kf_v11.classify import infer_roles, invalid_driver_mask
from kf_v11.fk import roll_pose


@dataclass
class Driver:
    joint: int
    t0: int
    d: float
    pos: np.ndarray
    omega_row: np.ndarray  # [17, 3] outgoing ω to children
    lin_vel: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))

    def remaining(self, t: int) -> float:
        return max(float(self.d) - float(t - self.t0), 0.0)

    def active(self, t: int) -> bool:
        return int(t) >= int(self.t0) and float(t - self.t0) < float(self.d)


@dataclass
class State:
    t: int
    support: np.ndarray
    drivers: dict[int, Driver]
    pos: np.ndarray
    floor: float
    roles: dict[str, Any] = field(default_factory=dict)

    @property
    def driver_mask(self) -> np.ndarray:
        m = np.zeros(N_JOINTS, dtype=bool)
        for j in self.drivers:
            m[int(j)] = True
        return m


def snapshot(
    x: np.ndarray,
    xyz_vel: np.ndarray,
    ang_vel: np.ndarray,
    ang_acc: np.ndarray,
    t: int,
    *,
    floor: float,
    prev_support: np.ndarray | None,
    prev_drivers: dict[int, Driver] | None,
    d_min: float,
    d_max: float,
    refresh: set[int] | None = None,
    **role_kw: Any,
) -> State:
    roles = infer_roles(x, xyz_vel, t, floor=floor, prev_c=prev_support, **role_kw)
    t = int(t)
    w_vec = omega_vectors(x, xyz_vel, t)
    support = np.asarray(roles["support"], dtype=bool)
    redo = {int(j) for j in (refresh or set())}
    now_d = np.zeros(N_JOINTS, dtype=bool)
    if prev_drivers is None:
        now_d = np.asarray(roles["driver"], dtype=bool).copy()
    for j in redo:
        now_d[int(j)] = True
    now_d &= ~support
    prev = dict(prev_drivers or {})
    drivers: dict[int, Driver] = {}
    for j in np.flatnonzero(now_d).tolist():
        old = prev.get(int(j))
        if (
            old is not None
            and old.active(t)
            and int(old.joint) == int(j)
            and int(j) not in redo
        ):
            drivers[int(j)] = old
            continue
        d_len = duration_from_angle(ang_vel[t, j], ang_acc[t, j], d_min=d_min, d_max=d_max)
        drivers[int(j)] = Driver(
            joint=int(j),
            t0=t,
            d=float(d_len),
            pos=x[t].copy(),
            omega_row=w_vec[int(j)].copy(),
            lin_vel=np.asarray(xyz_vel[t, j], dtype=np.float64).copy(),
        )
    # Same joint stays related until its own d expires, even if the label flickers.
    for j, old in prev.items():
        j = int(j)
        if j in drivers or j in redo:
            continue
        if old.active(t) and not bool(support[j]):
            drivers[j] = old
    return State(
        t=t,
        support=support,
        drivers=drivers,
        pos=x[t].copy(),
        floor=float(floor),
        roles=roles,
    )


def attach_drivers(
    state: State,
    x: np.ndarray,
    xyz_vel: np.ndarray,
    ang_vel: np.ndarray,
    ang_acc: np.ndarray,
    t: int,
    joints: list[int],
    *,
    d_min: float,
    d_max: float,
) -> list[int]:
    """Start independent pulses for new driver joints. Does not add a key."""
    t = int(t)
    w_vec = omega_vectors(x, xyz_vel, t)
    started: list[int] = []
    for j in joints:
        j = int(j)
        old = state.drivers.get(j)
        if old is not None and old.active(t):
            continue
        if bool(state.support[j]):
            continue
        d_len = duration_from_angle(ang_vel[t, j], ang_acc[t, j], d_min=d_min, d_max=d_max)
        state.drivers[j] = Driver(
            joint=j,
            t0=t,
            d=float(d_len),
            pos=x[t].copy(),
            omega_row=w_vec[j].copy(),
            lin_vel=np.asarray(xyz_vel[t, j], dtype=np.float64).copy(),
        )
        started.append(j)
    return started


def drop_expired(state: State, t: int) -> None:
    dead = [j for j, dr in state.drivers.items() if not dr.active(t)]
    for j in dead:
        del state.drivers[j]


def leftover_driver_joints(
    joint_err: np.ndarray,
    support: np.ndarray,
    active: Iterable[int] | dict[int, Any],
    *,
    planted: bool,
    max_drivers: int,
    eps: float,
) -> list[int]:
    """Joints whose leftover after prior FK should start a new pulse."""
    err = np.asarray(joint_err, dtype=np.float64).reshape(-1)
    score = err.copy()
    bad = invalid_driver_mask(planted=bool(planted))
    score[np.asarray(support, dtype=bool)] = -1.0
    score[bad] = -1.0
    for j in CONTACT_LEAVES:
        score[int(j)] = -1.0
    running = set(int(k) for k in (active.keys() if isinstance(active, dict) else active))
    for j in running:
        score[int(j)] = -1.0
    peak = float(np.max(err)) if err.size else 0.0
    need = max(0.5 * float(eps), 0.5 * peak)
    picked: list[int] = []
    slots = max(int(max_drivers) - len(running), 0)
    for _ in range(slots):
        j = int(np.argmax(score))
        if float(score[j]) < need:
            break
        picked.append(j)
        score[j] = -1.0
    return picked


def residual_from(
    x: np.ndarray,
    state: State,
    *,
    t1: int | None = None,
    driver_scale: float = 0.4,
) -> tuple[np.ndarray, np.ndarray]:
    """Leftover after unfinished-driver FK superposition, from state.t+1 to t1.

    ``driver_scale`` is ignored: the residual is pose error after subtracting
    the prior pulses, not a separate C∪D probe term.
    """
    del driver_scale
    t0 = int(state.t)
    t_end = int(x.shape[0] if t1 is None else t1)
    n = t_end - t0 - 1
    if n <= 0:
        z = np.zeros((0,), dtype=np.float64)
        return z, np.zeros((0, N_JOINTS), dtype=np.float64)
    joint_err = np.zeros((n, N_JOINTS), dtype=np.float64)
    pin = np.asarray(state.pos, dtype=np.float64)
    support = np.asarray(state.support, dtype=bool)
    for i, t in enumerate(range(t0 + 1, t_end)):
        pred = roll_pose(pin, state.drivers.values(), t, t0, support, pin)
        delta = x[t] - pred
        joint_err[i] = np.sqrt(np.sum(delta * delta, axis=-1))
    comb = np.max(joint_err, axis=1)
    return comb, joint_err


def event_payload(state: State, *, reason: str, err_mm: float, entropy: float) -> dict[str, Any]:
    drivers = []
    for j, dr in sorted(state.drivers.items()):
        children = []
        for ch in CHILDREN[int(j)]:
            w = dr.omega_row[ch]
            if float(np.linalg.norm(w)) < 1e-10:
                continue
            children.append({"child": int(ch), "omega": np.asarray(w, dtype=float).tolist()})
        drivers.append(
            {
                "joint": int(j),
                "name": NAMES[int(j)],
                "t0": int(dr.t0),
                "d": float(dr.d),
                "remaining": float(dr.remaining(state.t)),
                "children": children,
            }
        )
    return {
        "t": int(state.t),
        "reason": str(reason),
        "joints_support": list(state.roles.get("joints_support") or []),
        "joints_driver": list(state.roles.get("joints_driver") or []),
        "n_support": int(state.roles.get("n_support", int(np.sum(state.support)))),
        "n_driver": int(len(state.drivers)),
        "n_fk": int(state.roles.get("n_fk", 0)),
        "err_mm": float(err_mm),
        "entropy": float(entropy),
        "drivers": drivers,
        "support": np.asarray(state.support, dtype=bool).tolist(),
    }
