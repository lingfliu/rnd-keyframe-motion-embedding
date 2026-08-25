"""Compact-17 skeleton: names, parents, descendants."""

from __future__ import annotations

import numpy as np

from kf_v6.geometry import H36M17_BONES, H36M17_JOINT_NAMES

N_JOINTS = 17
NAMES: tuple[str, ...] = H36M17_JOINT_NAMES

PARENT: tuple[int, ...] = (-1,) * N_JOINTS
_PARENT = [-1] * N_JOINTS
for p, c in H36M17_BONES:
    _PARENT[c] = p
PARENT = tuple(_PARENT)

CHILDREN: tuple[tuple[int, ...], ...] = tuple(
    tuple(c for c, p in enumerate(PARENT) if p == j) for j in range(N_JOINTS)
)

FEET: tuple[int, ...] = (3, 6)
KNEES: tuple[int, ...] = (2, 5)
HIPS: tuple[int, ...] = (1, 4)
HANDS: tuple[int, ...] = (13, 16)
ELBOWS: tuple[int, ...] = (12, 15)
SHOULDERS: tuple[int, ...] = (11, 14)
SPINE: tuple[int, ...] = (7, 8, 9)
ROOT = 0
LEAVES: tuple[int, ...] = (3, 6, 10, 13, 16)
LOWER: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6)
UPPER: tuple[int, ...] = (7, 8, 9, 10, 11, 12, 13, 14, 15, 16)


def descendants(j: int) -> tuple[int, ...]:
    out: list[int] = []
    stack = list(CHILDREN[j])
    while stack:
        c = stack.pop()
        out.append(c)
        stack.extend(CHILDREN[c])
    return tuple(out)


DESCENDANTS: tuple[tuple[int, ...], ...] = tuple(descendants(j) for j in range(N_JOINTS))


def part_of(j: int) -> str:
    return "lower" if int(j) in LOWER else "upper"
