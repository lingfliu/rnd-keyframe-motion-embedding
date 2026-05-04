from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np


class BaseLoader(ABC):
    def __init__(self, name: str) -> None:
        self.name = name

    @abstractmethod
    def parse(self, src_path: str | Path) -> dict[str, Any]:
        """Parse raw or consolidated source data."""
        raise NotImplementedError("Subclasses must implement parse().")

    @abstractmethod
    def load(self, src_dir: str = "./", dst_dir: str = "./loaded") -> dict[str, Any]:
        """Load and optionally materialize processed dataset artifacts."""
        raise NotImplementedError("Subclasses must implement load().")

    def normalize(
        self,
        data: np.ndarray,
        norm_type: str = "zscore",
        keep_trajactory: bool = False,
    ) -> np.ndarray:
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim < 2:
            raise ValueError(f"Expected data with ndim>=2, got shape {arr.shape}")

        if norm_type == "none":
            return arr

        if norm_type == "zscore":
            mean = arr.mean(axis=0, keepdims=True)
            std = arr.std(axis=0, keepdims=True) + 1e-6
            out = (arr - mean) / std
        elif norm_type == "minmax":
            min_v = arr.min(axis=0, keepdims=True)
            max_v = arr.max(axis=0, keepdims=True)
            out = (arr - min_v) / (max_v - min_v + 1e-6)
        elif norm_type == "cartesian":
            # Input is already Cartesian coordinates/angles in most H36M flows.
            out = arr
        else:
            raise ValueError(f"Unsupported norm_type: {norm_type}")

        if keep_trajactory:
            return out
        return out - out[:, :1, ...]

