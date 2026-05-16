from __future__ import annotations

import torch

# Parent map and traversal order aligned with dataview.human36m_view
PARENTS = {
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
ORDER = [0, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 4, 5, 6, 1, 2, 3]

BONE_VEC = {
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
BONE_LEN = {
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


def _euler_xyz_to_matrix_deg(angles_deg: torch.Tensor) -> torch.Tensor:
    """angles_deg [...,3] -> rotation matrix [...,3,3] with Rz @ Ry @ Rx."""
    ang = torch.deg2rad(angles_deg)
    ax, ay, az = ang.unbind(dim=-1)
    cx, sx = torch.cos(ax), torch.sin(ax)
    cy, sy = torch.cos(ay), torch.sin(ay)
    cz, sz = torch.cos(az), torch.sin(az)

    zeros = torch.zeros_like(cx)
    ones = torch.ones_like(cx)

    rx = torch.stack(
        [
            torch.stack([ones, zeros, zeros], dim=-1),
            torch.stack([zeros, cx, -sx], dim=-1),
            torch.stack([zeros, sx, cx], dim=-1),
        ],
        dim=-2,
    )
    ry = torch.stack(
        [
            torch.stack([cy, zeros, sy], dim=-1),
            torch.stack([zeros, ones, zeros], dim=-1),
            torch.stack([-sy, zeros, cy], dim=-1),
        ],
        dim=-2,
    )
    rz = torch.stack(
        [
            torch.stack([cz, -sz, zeros], dim=-1),
            torch.stack([sz, cz, zeros], dim=-1),
            torch.stack([zeros, zeros, ones], dim=-1),
        ],
        dim=-2,
    )
    return rz @ ry @ rx


def angles_sequence_to_xyz_torch(seq_angles: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Torch FK equivalent of Human36mDataView._angles_sequence_to_xyz.
    Input shape: [..., 17, 3] raw-angle representation in degrees.
    Output shape: [..., 17, 3] XYZ joints.
    """
    if seq_angles.size(-2) < 17 or seq_angles.size(-1) != 3:
        raise ValueError(f"Expected [...,17,3] raw angles, got {tuple(seq_angles.shape)}")

    prefix = seq_angles.shape[:-2]
    angles = seq_angles[..., :17, :].reshape(-1, 17, 3)
    n = angles.size(0)
    device = angles.device
    dtype = angles.dtype

    eye = torch.eye(3, device=device, dtype=dtype).view(1, 3, 3).expand(n, -1, -1)

    # Use Python maps + final stack to avoid in-place tensor writes that can
    # break autograd versioning on MPS during backward.
    pos_map: dict[int, torch.Tensor] = {0: angles[:, 0]}  # root translation-like component
    rot_map: dict[int, torch.Tensor] = {0: eye}

    for node in ORDER[1:]:
        parent = PARENTS[node]
        parent_rot = rot_map[parent]
        local_r = _euler_xyz_to_matrix_deg(angles[:, node])
        node_rot = parent_rot @ local_r
        edge = (parent, node)
        direction = torch.tensor(BONE_VEC[edge], device=device, dtype=dtype)
        direction = direction / direction.norm().clamp_min(eps)
        bone = direction * float(BONE_LEN[edge])
        # Standard FK recursion: offset is expressed in parent coordinate frame.
        offset = (parent_rot @ bone.view(1, 3, 1)).squeeze(-1)
        pos_map[node] = pos_map[parent] + offset
        rot_map[node] = node_rot

    pos = torch.stack([pos_map[j] for j in range(17)], dim=1)
    return pos.reshape(*prefix, 17, 3)

