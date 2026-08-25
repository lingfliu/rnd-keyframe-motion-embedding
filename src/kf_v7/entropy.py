"""Residual entropy of a motion window.

A frame's leftover information is the Gaussian code-length of its residual
after the current interpolant. Sequence entropy is that magnitude plus the
Shannon entropy of where the leftover mass sits. Both fall when a high-surprise
frame is absorbed as a key.
"""

from __future__ import annotations

import numpy as np

from kf_v6.geometry import H36M17_JOINT_WEIGHTS, H36M_SKELETON_CONNECTIONS


def hop_from_root(num_joints: int) -> np.ndarray:
    """Number of bone segments along the skeleton tree from joint 0."""
    n = max(int(num_joints), 1)
    adj: list[list[int]] = [[] for _ in range(n)]
    for i, j in H36M_SKELETON_CONNECTIONS:
        if 0 <= i < n and 0 <= j < n:
            adj[i].append(j)
            adj[j].append(i)
    dist = np.full(n, -1, dtype=np.int64)
    dist[0] = 0
    queue = [0]
    head = 0
    while head < len(queue):
        u = queue[head]
        head += 1
        for v in adj[u]:
            if dist[v] < 0:
                dist[v] = dist[u] + 1
                queue.append(v)
    if np.any(dist < 0):
        fill = int(max(int(dist.max()), 0))
        dist[dist < 0] = fill
    return dist


def joint_weights(num_joints: int, scheme: str = "legacy") -> np.ndarray:
    """Per-joint weights used in residual energy. Sum to 1.

    * ``legacy``: hand-set H36M-17 weights (feet/hands up, root down).
    * ``hop_inv``: ``1 / (d_j + 1)`` where ``d_j`` is bone-hops from joint 0.
      Root has ``d=0`` so this is well-defined; distal joints get *smaller*
      weight, which offsets Cartesian error that grows along the chain.
    """
    n = max(int(num_joints), 1)
    name = str(scheme).strip().lower()
    if name in ("hop_inv", "tree_inv", "inv_hop"):
        hops = hop_from_root(n).astype(np.float64)
        w = 1.0 / (hops + 1.0)
    elif name in ("legacy", "h36m", "default"):
        w = np.asarray(H36M17_JOINT_WEIGHTS[:n], dtype=np.float64)
        if w.size < n:
            w = np.pad(w, (0, n - w.size), constant_values=1.0)
    else:
        raise ValueError(f"unknown joint-weight scheme={scheme!r}")
    s = float(w.sum())
    return w / s if s > 0 else np.ones(n, dtype=np.float64) / n


def frame_energy(residual: np.ndarray, weights: np.ndarray, *, eps: float = 1e-12) -> np.ndarray:
    """``[T]`` joint-weighted squared residual (mm²)."""
    r = np.asarray(residual, dtype=np.float64)
    dist2 = np.sum(r * r, axis=-1)
    w = np.asarray(weights, dtype=np.float64).reshape(1, -1)
    return np.sum(w * dist2, axis=-1) + float(eps)


def frame_entropy(energy: np.ndarray, *, eps: float = 1e-12) -> np.ndarray:
    """Per-frame surprise ``½ log e_t``. Argmax coincides with max residual energy."""
    return 0.5 * np.log(np.asarray(energy, dtype=np.float64) + float(eps))


def sequence_entropy(
    energy: np.ndarray,
    *,
    place_weight: float = 1.0,
    eps: float = 1e-12,
) -> dict[str, float]:
    """Scalar leftover entropy of the whole window.

    ``H_mag = ½ log mean(e)`` shrinks when the residual gets smaller.
    ``H_place = -∑ p log p`` with ``p ∝ e`` shrinks when leftover mass
    concentrates, then drops toward 0 as energy itself vanishes.
    """
    e = np.asarray(energy, dtype=np.float64)
    mag = 0.5 * float(np.log(float(e.mean()) + float(eps)))
    p = e / max(float(e.sum()), float(eps))
    place = float(-(p * np.log(p + float(eps))).sum())
    total = mag + float(place_weight) * place
    mpjpe = float(np.sqrt(np.maximum(e, 0.0)).mean())
    return {
        "H": total,
        "H_mag": mag,
        "H_place": place,
        "mean_energy": float(e.mean()),
        "mpjpe": mpjpe,
    }
