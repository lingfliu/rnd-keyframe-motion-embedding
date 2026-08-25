"""Geometry helpers for KFNetV6.

Human3.6M compact-17 joints. Cartesian splits (``pose_representation=xyz``) use
directed bone vectors; angle splits (``raw_angles``) keep joint Euler channels
with wrap-aware differences.
"""

from __future__ import annotations

import math

import torch


# Compact H36M-17 joint order used by ``data_utils.canonicalize_pose_sequence``.
H36M17_JOINT_NAMES: tuple[str, ...] = (
    "root",
    "r_hip",
    "r_knee",
    "r_foot",
    "l_hip",
    "l_knee",
    "l_foot",
    "spine",
    "thorax",
    "neck",
    "head",
    "l_shoulder",
    "l_elbow",
    "l_wrist",
    "r_shoulder",
    "r_elbow",
    "r_wrist",
)

# End-effectors and distal limbs carry more identity of a motion than the root.
# Root is down-weighted: in this dataset it is a millimetre translation, not an angle.
H36M17_JOINT_WEIGHTS: tuple[float, ...] = (
    0.15,  # root translation
    0.80,
    1.00,
    1.50,  # right leg
    0.80,
    1.00,
    1.50,  # left leg
    0.55,
    0.65,
    0.80,
    1.30,  # spine / head
    0.80,
    1.10,
    1.55,  # left arm
    0.80,
    1.10,
    1.55,  # right arm
)

H36M_SKELETON_CONNECTIONS: list[tuple[int, int]] = [
    (0, 7),
    (7, 8),
    (8, 9),
    (9, 10),
    (8, 11),
    (11, 12),
    (12, 13),
    (8, 14),
    (14, 15),
    (15, 16),
    (0, 4),
    (4, 5),
    (5, 6),
    (0, 1),
    (1, 2),
    (2, 3),
]

# Parent → child. Same edges as ``H36M_SKELETON_CONNECTIONS``, oriented outward.
H36M17_BONES: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 2),
    (2, 3),
    (0, 4),
    (4, 5),
    (5, 6),
    (0, 7),
    (7, 8),
    (8, 9),
    (9, 10),
    (8, 11),
    (11, 12),
    (12, 13),
    (8, 14),
    (14, 15),
    (15, 16),
)

# Limb chains (compact-17 indices), used by the per-chain detector.
H36M17_CHAINS: tuple[tuple[int, ...], ...] = (
    (1, 2, 3),
    (4, 5, 6),
    (7, 8, 9, 10),
    (11, 12, 13),
    (14, 15, 16),
)


def wrap_angle_deg(delta: torch.Tensor) -> torch.Tensor:
    """Map an angular difference in degrees to ``(-180, 180]``."""
    return torch.remainder(delta + 180.0, 360.0) - 180.0


def default_joint_weights(num_joints: int, device=None, dtype=None) -> torch.Tensor:
    if num_joints == len(H36M17_JOINT_WEIGHTS):
        w = torch.tensor(H36M17_JOINT_WEIGHTS, device=device, dtype=dtype)
    else:
        w = torch.ones(num_joints, device=device, dtype=dtype)
    return w


def default_angle_joint_mask(
    num_joints: int,
    *,
    root_is_translation: bool = True,
    device=None,
) -> torch.Tensor:
    """True for joints whose 3 channels are treated as Euler-like angles."""
    mask = torch.ones(num_joints, device=device, dtype=torch.bool)
    if root_is_translation and num_joints > 0:
        mask[0] = False
    return mask


def canonicalize_root_translation(
    x: torch.Tensor,
    *,
    root_is_translation: bool = True,
    cartesian: bool = False,
) -> torch.Tensor:
    """Subtract the window-start root so absolute world position does not dominate.

    ``x`` is ``[B, T, J, C]``.

    * Angle sequences: only joint 0 is a translation; joints 1..J-1 stay as
      Euler channels and must not be shifted.
    * Cartesian sequences (``cartesian=True``): subtract the start-root from
      every joint so bone lengths and relative pose are preserved while the
      clip begins at the origin.
    """
    if not root_is_translation or x.size(2) == 0:
        return x
    origin = x[:, :1, :1, :]
    if cartesian:
        return x - origin
    root = x[:, :, :1, :] - origin
    return torch.cat([root, x[:, :, 1:, :]], dim=2)


def temporal_diff(
    x: torch.Tensor,
    angle_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """First backward difference, with optional circular wrap on angle joints.

    The first frame is copied so the length stays ``T`` (``v_0 = 0`` after wrap).
    """
    prev = torch.cat([x[:, :1], x[:, :-1]], dim=1)
    dx = x - prev
    if angle_mask is None:
        return dx
    wrapped = wrap_angle_deg(dx)
    mask = angle_mask.to(dtype=x.dtype).view(1, 1, -1, 1)
    return mask * wrapped + (1.0 - mask) * dx


def circular_delta(
    x_hat: torch.Tensor,
    x: torch.Tensor,
    angle_mask: torch.Tensor,
) -> torch.Tensor:
    """Per-channel residual: wrapped degrees on angle joints, Euclidean elsewhere."""
    raw = x_hat - x
    wrapped = wrap_angle_deg(raw)
    mask = angle_mask.to(dtype=x.dtype).view(1, 1, -1, 1)
    return mask * wrapped + (1.0 - mask) * raw


DEG2RAD = math.pi / 180.0


def bone_vectors(
    x: torch.Tensor,
    parents: torch.Tensor,
    children: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Directed bones of a Cartesian pose.

    ``x`` is ``[B, T, J, 3]``. ``parents`` / ``children`` are ``[E]`` int64.
    Returns ``(vector, unit_direction, length)`` each ``[B, T, E, ...]``.
    """
    vec = x[:, :, children, :] - x[:, :, parents, :]
    length = vec.pow(2).sum(dim=-1, keepdim=True).clamp_min(eps).sqrt()
    direction = vec / length
    return vec, direction, length


def fk_from_bone_directions(
    root: torch.Tensor,
    direction: torch.Tensor,
    length: torch.Tensor,
    parents: torch.Tensor,
    children: torch.Tensor,
    num_joints: int,
) -> torch.Tensor:
    """Rebuild Cartesian poses from root translation and unit bone directions.

    ``root`` is ``[B, T, 3]``, ``direction`` is ``[B, T, E, 3]``, ``length`` is
    ``[B, T, E, 1]`` (broadcastable). ``parents`` / ``children`` are ``[E]``.
    Bones must be listed parent-before-child (tree order).
    """
    b, t, _, c = direction.shape
    pos = root.new_zeros(b, t, int(num_joints), c)
    pos[:, :, 0, :] = root
    vec = direction * length
    for i in range(int(parents.numel())):
        p = parents[i]
        ch = children[i]
        pos[:, :, ch, :] = pos[:, :, p, :] + vec[:, :, i, :]
    return pos
