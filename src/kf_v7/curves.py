"""Mean entropy-vs-iteration curves (windows that stop early keep their last H)."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def mean_h_curve(h_by_iter: list[list[float]]) -> np.ndarray:
    if not h_by_iter:
        return np.zeros((1,), dtype=np.float64)
    max_len = max(len(h) for h in h_by_iter)
    padded = np.full((len(h_by_iter), max_len), np.nan, dtype=np.float64)
    for i, h in enumerate(h_by_iter):
        arr = np.asarray(h, dtype=np.float64)
        padded[i, : arr.size] = arr
        if arr.size < max_len:
            padded[i, arr.size :] = arr[-1]
    return np.nanmean(padded, axis=0)


def plot_entropy_curve(
    path: Path,
    mean_h: np.ndarray,
    *,
    title: str = "Residual entropy vs greedy steps",
    label: str | None = None,
) -> None:
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.2, 3.5))
    ax.plot(np.arange(mean_h.size), mean_h, marker="o", ms=4, color="#1d4ed8", label=label)
    ax.set_xlabel("iteration (keys absorbed)")
    ax.set_ylabel("mean sequence entropy H")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    if label:
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_entropy_overlay(
    path: Path,
    curves: dict[str, np.ndarray],
    *,
    counts: dict[str, int] | None = None,
    pooled: np.ndarray | None = None,
    pooled_n: int | None = None,
    title: str = "Residual entropy vs greedy steps",
) -> None:
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    colors = {"train": "#1d4ed8", "val": "#dc2626", "test": "#059669"}
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for name, mean_h in curves.items():
        n = None if counts is None else counts.get(name)
        label = name if n is None else f"{name}  ({n} windows)"
        ax.plot(
            np.arange(mean_h.size),
            mean_h,
            marker="o",
            ms=4,
            lw=1.8,
            color=colors.get(name, "#334155"),
            label=label,
        )
    if pooled is not None and pooled.size:
        pl = "all" if pooled_n is None else f"all  ({pooled_n} windows)"
        ax.plot(
            np.arange(pooled.size),
            pooled,
            marker="s",
            ms=4,
            lw=2.2,
            color="#0f172a",
            ls="--",
            label=pl,
        )
    ax.set_xlabel("iteration (keys absorbed)")
    ax.set_ylabel("mean sequence entropy H")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
