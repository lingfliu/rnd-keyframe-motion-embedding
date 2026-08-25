"""Canonical Human3.6M forward kinematics.

The previous 17-joint routine used invented bone directions, invented lengths,
and zeroed the root rotation. This module is the Martinez / Jain H36M skeleton
used with the 99-D exponential-map dump (3-D root translation + 32×3 expmap):

- 32-joint tree and millimetre rest offsets from
  ``una-dinosauria/human-motion-prediction`` ``forward_kinematics._some_variables``
  (MATLAB ``exp2xyz.m`` / H36M toolbox skeleton).
- Seven site joints have no DOF (identity rotation).
- Native H36M coordinates are Y-up; this repo stores root translation Z-up,
  so we run FK in Y-up and swap Y/Z on the way in and out.

This dump is compact 17, not 99-D expmap: joint 0 is millimetre translation
and joints 1–16 are Euler-like degrees. Missing 32-tree joints (collars, extra
spine, foot/hand sites) are not in the file. Default ``missing_joints='tpose_collars'``
gives the left/right collar a fixed ±90° yaw so arms leave the torso; pass
``missing_joints='identity'`` for a strict zero-fill. Root rotation was overwritten
by translation, so pelvis facing is identity unless ``root_rotation`` is supplied.

``angles_sequence_to_xyz_torch`` is differentiable and is the single source of
truth for spatial MPJPE and skeleton visualisation.
"""

from __future__ import annotations

import math
from typing import Literal

import torch

from data_utils import H36M_32_TO_17_INDICES


AngleMode = Literal["euler_zxy", "euler_xyz", "expmap_rad", "expmap_deg"]
ComposeMode = Literal["column", "matlab"]
MissingJoints = Literal["identity", "tpose_collars"]
AlignMode = Literal["none", "root"]


# 1-based H36M parent array minus 1. Root is -1.
H36M32_PARENTS: tuple[int, ...] = (
    -1,
    0,
    1,
    2,
    3,
    4,
    0,
    6,
    7,
    8,
    9,
    0,
    11,
    12,
    13,
    14,
    12,
    16,
    17,
    18,
    19,
    20,
    19,
    22,
    12,
    24,
    25,
    26,
    27,
    28,
    27,
    30,
)

# Rest-pose offsets in millimetres, H36M native Y-up (legs along −Y).
H36M32_OFFSETS_YUP: tuple[tuple[float, float, float], ...] = (
    (0.000000, 0.000000, 0.000000),
    (-132.948591, 0.000000, 0.000000),
    (0.000000, -442.894612, 0.000000),
    (0.000000, -454.206447, 0.000000),
    (0.000000, 0.000000, 162.767078),
    (0.000000, 0.000000, 74.999437),
    (132.948826, 0.000000, 0.000000),
    (0.000000, -442.894413, 0.000000),
    (0.000000, -454.206590, 0.000000),
    (0.000000, 0.000000, 162.767426),
    (0.000000, 0.000000, 74.999948),
    (0.000000, 0.100000, 0.000000),
    (0.000000, 233.383263, 0.000000),
    (0.000000, 257.077681, 0.000000),
    (0.000000, 121.134938, 0.000000),
    (0.000000, 115.002227, 0.000000),
    (0.000000, 257.077681, 0.000000),
    (0.000000, 151.034226, 0.000000),
    (0.000000, 278.882773, 0.000000),
    (0.000000, 251.733451, 0.000000),
    (0.000000, 0.000000, 0.000000),
    (0.000000, 0.000000, 99.999627),
    (0.000000, 100.000188, 0.000000),
    (0.000000, 0.000000, 0.000000),
    (0.000000, 257.077681, 0.000000),
    (0.000000, 151.031437, 0.000000),
    (0.000000, 278.892924, 0.000000),
    (0.000000, 251.728680, 0.000000),
    (0.000000, 0.000000, 0.000000),
    (0.000000, 0.000000, 99.999888),
    (0.000000, 137.499922, 0.000000),
    (0.000000, 0.000000, 0.000000),
)

H36M32_JOINT_NAMES: tuple[str, ...] = (
    "Hip",
    "RHip",
    "RKnee",
    "RAnkle",
    "RFoot",
    "RFootTip",
    "LHip",
    "LKnee",
    "LAnkle",
    "LFoot",
    "LFootTip",
    "Spine",
    "Spine1",
    "Neck",
    "Head",
    "HeadTop",
    "LCollar",
    "LShoulder",
    "LElbow",
    "LWrist",
    "LHand",
    "LHandThumb",
    "LHandSite",
    "LHandSite2",
    "RCollar",
    "RShoulder",
    "RElbow",
    "RWrist",
    "RHand",
    "RHandThumb",
    "RHandSite",
    "RHandSite2",
)

# Compact-17 index → H36M-32 index (same tuple as data_utils.H36M_32_TO_17_INDICES).
H36M17_FROM_32: tuple[int, ...] = tuple(int(i) for i in H36M_32_TO_17_INDICES)

_LCOLLAR, _RCOLLAR = 16, 24


def _swap_yz(points: torch.Tensor) -> torch.Tensor:
    """Y-up ↔ Z-up. Involution: applying twice is identity."""
    return points[..., [0, 2, 1]]


def _rot_x(angle: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(angle), torch.sin(angle)
    z, o = torch.zeros_like(c), torch.ones_like(c)
    row0 = torch.stack([o, z, z], dim=-1)
    row1 = torch.stack([z, c, -s], dim=-1)
    row2 = torch.stack([z, s, c], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def _rot_y(angle: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(angle), torch.sin(angle)
    z, o = torch.zeros_like(c), torch.ones_like(c)
    row0 = torch.stack([c, z, s], dim=-1)
    row1 = torch.stack([z, o, z], dim=-1)
    row2 = torch.stack([-s, z, c], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def _rot_z(angle: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(angle), torch.sin(angle)
    z, o = torch.zeros_like(c), torch.ones_like(c)
    row0 = torch.stack([c, -s, z], dim=-1)
    row1 = torch.stack([s, c, z], dim=-1)
    row2 = torch.stack([z, z, o], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def euler_to_rotmat(angles_deg: torch.Tensor, mode: AngleMode) -> torch.Tensor:
    """``angles_deg[..., 3]`` → ``[..., 3, 3]``. ``euler_zxy`` is BVH / H36M-to-BVH."""
    ang = torch.deg2rad(angles_deg)
    ax, ay, az = ang.unbind(dim=-1)
    rx, ry, rz = _rot_x(ax), _rot_y(ay), _rot_z(az)
    if mode == "euler_zxy":
        return rz @ rx @ ry
    if mode == "euler_xyz":
        return rz @ ry @ rx
    raise ValueError(f"Not an Euler mode: {mode}")


def expmap_to_rotmat(r: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Rodrigues formula, MATLAB ``expmap2rotmat.m``."""
    theta = r.norm(dim=-1, keepdim=True).clamp_min(eps)
    k = r / theta
    kx, ky, kz = k.unbind(dim=-1)
    z = torch.zeros_like(kx)
    row0 = torch.stack([z, -kz, ky], dim=-1)
    row1 = torch.stack([kz, z, -kx], dim=-1)
    row2 = torch.stack([-ky, kx, z], dim=-1)
    skew = torch.stack([row0, row1, row2], dim=-2)
    eye = torch.eye(3, device=r.device, dtype=r.dtype).expand(r.shape[:-1] + (3, 3))
    th = theta.unsqueeze(-1)
    return eye + torch.sin(th) * skew + (1.0 - torch.cos(th)) * (skew @ skew)


def _angles_to_rotmat(angles: torch.Tensor, mode: AngleMode, eps: float) -> torch.Tensor:
    if mode in ("euler_zxy", "euler_xyz"):
        return euler_to_rotmat(angles, mode)
    if mode == "expmap_deg":
        return expmap_to_rotmat(torch.deg2rad(angles), eps=eps)
    if mode == "expmap_rad":
        return expmap_to_rotmat(angles, eps=eps)
    raise ValueError(f"Unknown angle_mode={mode}")


def _tpose_collar_rotmats(device, dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Map local +Y bone onto ±X so arms leave the torso when collar angles are missing."""
    half_pi = torch.tensor(0.5 * math.pi, device=device, dtype=dtype)
    return _rot_z(-half_pi), _rot_z(half_pi)


def _fk32_from_rotmats(
    rot_local: torch.Tensor,
    trans_yup: torch.Tensor,
    *,
    compose: ComposeMode,
) -> torch.Tensor:
    """``rot_local [N,32,3,3]``, ``trans_yup [N,3]`` → ``xyz_yup [N,32,3]``."""
    device, dtype = rot_local.device, rot_local.dtype
    offsets = torch.tensor(H36M32_OFFSETS_YUP, device=device, dtype=dtype)
    parents = H36M32_PARENTS

    pos: dict[int, torch.Tensor] = {}
    rot: dict[int, torch.Tensor] = {}
    pos[0] = trans_yup + offsets[0].view(1, 3)
    rot[0] = rot_local[:, 0]

    for node in range(1, 32):
        parent = parents[node]
        r_p = rot[parent]
        r_l = rot_local[:, node]
        off = offsets[node].view(1, 3, 1)
        if compose == "column":
            r_w = r_p @ r_l
            delta = (r_p @ off).squeeze(-1)
        elif compose == "matlab":
            r_w = r_l @ r_p
            delta = (r_p.transpose(-1, -2) @ off).squeeze(-1)
        else:
            raise ValueError(f"Unknown compose={compose}")
        pos[node] = pos[parent] + delta
        rot[node] = r_w

    return torch.stack([pos[j] for j in range(32)], dim=1)


def pack_compact17_to_rot32(
    compact: torch.Tensor,
    *,
    angle_mode: AngleMode,
    missing_joints: MissingJoints,
    root_rotation: torch.Tensor | None,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``compact [N,17,3]`` (joint 0 = Z-up translation) → ``(rot32 [N,32,3,3], trans_yup [N,3])``."""
    n = compact.size(0)
    device, dtype = compact.device, compact.dtype
    eye = torch.eye(3, device=device, dtype=dtype).view(1, 1, 3, 3).expand(n, 32, 3, 3).clone()
    if missing_joints == "tpose_collars":
        l_r, r_r = _tpose_collar_rotmats(device, dtype)
        eye[:, _LCOLLAR] = l_r.view(1, 3, 3).expand(n, 3, 3)
        eye[:, _RCOLLAR] = r_r.view(1, 3, 3).expand(n, 3, 3)
    elif missing_joints != "identity":
        raise ValueError(f"Unknown missing_joints={missing_joints}")

    driven = compact[:, 1:, :]
    driven_rot = _angles_to_rotmat(driven, angle_mode, eps)
    for compact_j, orig_j in enumerate(H36M17_FROM_32):
        if compact_j == 0:
            continue
        eye[:, orig_j] = driven_rot[:, compact_j - 1]

    if root_rotation is not None:
        if root_rotation.shape[-2:] != (3, 3):
            raise ValueError(f"root_rotation must be [...,3,3], got {tuple(root_rotation.shape)}")
        eye[:, 0] = root_rotation.to(device=device, dtype=dtype).expand(n, 3, 3)
    trans_yup = _swap_yz(compact[:, 0, :])
    return eye, trans_yup


def fk32_xyz(
    rot_local: torch.Tensor,
    trans_yup: torch.Tensor,
    *,
    compose: ComposeMode = "column",
    output_up: Literal["y", "z"] = "z",
) -> torch.Tensor:
    xyz = _fk32_from_rotmats(rot_local, trans_yup, compose=compose)
    if output_up == "z":
        return _swap_yz(xyz)
    if output_up == "y":
        return xyz
    raise ValueError(f"Unknown output_up={output_up}")


def gather_compact17(xyz32: torch.Tensor) -> torch.Tensor:
    idx = torch.tensor(H36M17_FROM_32, device=xyz32.device, dtype=torch.long)
    return xyz32.index_select(dim=-2, index=idx)


def angles_sequence_to_xyz_torch(
    seq_angles: torch.Tensor,
    eps: float = 1e-8,
    *,
    angle_mode: AngleMode = "euler_zxy",
    compose: ComposeMode = "column",
    missing_joints: MissingJoints = "tpose_collars",
    root_rotation: torch.Tensor | None = None,
    output_up: Literal["y", "z"] = "z",
    return_32: bool = False,
) -> torch.Tensor:
    """Compact-17 raw_angles ``[..., 17, 3]`` → Cartesian ``[..., 17, 3]`` (Z-up mm).

    Joint 0 is treated as root translation. Joints 1–16 are converted with
    ``angle_mode`` and scattered onto the H36M-32 tree. Differentiable.
    """
    if seq_angles.size(-2) < 17 or seq_angles.size(-1) != 3:
        raise ValueError(f"Expected [...,17,3] raw angles, got {tuple(seq_angles.shape)}")
    prefix = seq_angles.shape[:-2]
    compact = seq_angles[..., :17, :].reshape(-1, 17, 3)
    rot32, trans = pack_compact17_to_rot32(
        compact,
        angle_mode=angle_mode,
        missing_joints=missing_joints,
        root_rotation=root_rotation,
        eps=eps,
    )
    xyz32 = fk32_xyz(rot32, trans, compose=compose, output_up=output_up)
    if return_32:
        return xyz32.reshape(*prefix, 32, 3)
    return gather_compact17(xyz32).reshape(*prefix, 17, 3)


def angles_sequence_to_xyz(seq_angles, **kwargs):
    """NumPy wrapper around :func:`angles_sequence_to_xyz_torch`."""
    import numpy as np

    arr = np.ascontiguousarray(seq_angles, dtype=np.float32)
    ten = torch.from_numpy(arr)
    out = angles_sequence_to_xyz_torch(ten, **kwargs)
    return out.detach().cpu().numpy()


def spatial_mpjpe(
    xyz_hat: torch.Tensor,
    xyz: torch.Tensor,
    *,
    align: AlignMode = "root",
) -> torch.Tensor:
    """Mean per-joint Euclidean error in millimetres.

    ``align='root'`` subtracts joint 0 (H36M Protocol I without Procrustes).
    """
    if align == "root":
        xyz_hat = xyz_hat - xyz_hat[..., :1, :]
        xyz = xyz - xyz[..., :1, :]
    elif align != "none":
        raise ValueError(f"Unknown align={align}")
    return (xyz_hat - xyz).pow(2).sum(dim=-1).clamp_min(0.0).sqrt().mean()


def pa_mpjpe(xyz_hat: torch.Tensor, xyz: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Procrustes-aligned MPJPE (H36M Protocol II), millimetres.

    Aligns ``xyz_hat`` to ``xyz`` per frame with a similarity transform
    (scale, rotation, translation), matching VideoPose3D ``p_mpjpe``.
    SVD runs on CPU when the source lives on MPS.
    """
    pred = xyz_hat.reshape(-1, xyz_hat.size(-2), 3)
    target = xyz.reshape(-1, xyz.size(-2), 3)
    if pred.device.type == "mps":
        pred_w, target_w = pred.cpu(), target.cpu()
    else:
        pred_w, target_w = pred, target

    mu_t = target_w.mean(dim=1, keepdim=True)
    mu_p = pred_w.mean(dim=1, keepdim=True)
    t0 = target_w - mu_t
    p0 = pred_w - mu_p
    norm_t = t0.pow(2).sum(dim=(1, 2), keepdim=True).sqrt().clamp_min(eps)
    norm_p = p0.pow(2).sum(dim=(1, 2), keepdim=True).sqrt().clamp_min(eps)
    t0 = t0 / norm_t
    p0 = p0 / norm_p
    h = t0.transpose(-1, -2) @ p0
    u, sig, vh = torch.linalg.svd(h)
    v = vh.transpose(-1, -2)
    r = v @ u.transpose(-1, -2)
    sign = torch.det(r).sign().view(-1, 1, 1)
    v = v.clone()
    v[:, :, -1] = v[:, :, -1] * sign.squeeze(-1)
    sig = sig.clone()
    sig[:, -1] = sig[:, -1] * sign.view(-1)
    r = v @ u.transpose(-1, -2)
    trace = sig.sum(dim=-1).view(-1, 1, 1)
    scale = trace * norm_t / norm_p
    shift = mu_t - scale * (mu_p @ r)
    aligned = scale * (pred_w @ r) + shift
    err = (aligned - target_w).pow(2).sum(dim=-1).clamp_min(0.0).sqrt().mean()
    return err.to(device=xyz_hat.device, dtype=xyz_hat.dtype)


# --- previous invented 17-joint FK, kept for audit comparison ----------------

_APPROX_PARENTS = {
    0: -1,
    7: 0,
    8: 7,
    9: 8,
    10: 9,
    11: 8,
    12: 11,
    13: 12,
    14: 8,
    15: 14,
    16: 15,
    4: 0,
    5: 4,
    6: 5,
    1: 0,
    2: 1,
    3: 2,
}
_APPROX_ORDER = [0, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 4, 5, 6, 1, 2, 3]
_APPROX_BONE_VEC = {
    (0, 7): (0.0, 0.0, 1.0),
    (7, 8): (0.0, 0.0, 1.0),
    (8, 9): (0.0, 0.0, 1.0),
    (9, 10): (0.0, 0.0, 1.0),
    (8, 11): (1.0, 0.0, 0.0),
    (11, 12): (1.0, 0.0, -0.3),
    (12, 13): (1.0, 0.0, -0.2),
    (8, 14): (-1.0, 0.0, 0.0),
    (14, 15): (-1.0, 0.0, -0.3),
    (15, 16): (-1.0, 0.0, -0.2),
    (0, 4): (0.45, 0.0, -1.0),
    (4, 5): (0.0, 0.0, -1.0),
    (5, 6): (0.0, 0.0, -1.0),
    (0, 1): (-0.45, 0.0, -1.0),
    (1, 2): (0.0, 0.0, -1.0),
    (2, 3): (0.0, 0.0, -1.0),
}
_APPROX_BONE_LEN = {
    (0, 7): 120.0,
    (7, 8): 110.0,
    (8, 9): 80.0,
    (9, 10): 80.0,
    (8, 11): 120.0,
    (11, 12): 130.0,
    (12, 13): 120.0,
    (8, 14): 120.0,
    (14, 15): 130.0,
    (15, 16): 120.0,
    (0, 4): 95.0,
    (4, 5): 210.0,
    (5, 6): 210.0,
    (0, 1): 95.0,
    (1, 2): 210.0,
    (2, 3): 210.0,
}


def approx_fk17_torch(seq_angles: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """The previous invented 17-joint FK. Do not use for metrics; audit only."""
    if seq_angles.size(-2) < 17 or seq_angles.size(-1) != 3:
        raise ValueError(f"Expected [...,17,3], got {tuple(seq_angles.shape)}")
    prefix = seq_angles.shape[:-2]
    angles = seq_angles[..., :17, :].reshape(-1, 17, 3)
    n = angles.size(0)
    device, dtype = angles.device, angles.dtype
    eye = torch.eye(3, device=device, dtype=dtype).view(1, 3, 3).expand(n, -1, -1)
    pos_map: dict[int, torch.Tensor] = {0: angles[:, 0]}
    rot_map: dict[int, torch.Tensor] = {0: eye}
    for node in _APPROX_ORDER[1:]:
        parent = _APPROX_PARENTS[node]
        local_r = euler_to_rotmat(angles[:, node], "euler_xyz")
        node_rot = rot_map[parent] @ local_r
        edge = (parent, node)
        direction = torch.tensor(_APPROX_BONE_VEC[edge], device=device, dtype=dtype)
        direction = direction / direction.norm().clamp_min(eps)
        bone = direction * float(_APPROX_BONE_LEN[edge])
        offset = (rot_map[parent] @ bone.view(1, 3, 1)).squeeze(-1)
        pos_map[node] = pos_map[parent] + offset
        rot_map[node] = node_rot
    pos = torch.stack([pos_map[j] for j in range(17)], dim=1)
    return pos.reshape(*prefix, 17, 3)
