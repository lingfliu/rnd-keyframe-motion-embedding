from pathlib import Path
from typing import Any

import numpy as np

from dataloader.base_loader import BaseLoader


class Human36mLoader(BaseLoader):
    def __init__(self) -> None:
        super().__init__(name="Human3.6M")

    def parse(self, src_path: str | Path) -> dict[str, Any]:
        src_path = Path(src_path).expanduser().resolve()
        consolidated_file = self._resolve_consolidated_path(src_path)
        data = np.load(consolidated_file, allow_pickle=True)

        required_keys = {"poses", "labels", "subjects"}
        missing_keys = required_keys - set(data.files)
        if missing_keys:
            raise KeyError(
                f"Missing keys in {consolidated_file}: {sorted(missing_keys)}"
            )

        poses = data["poses"]
        labels = data["labels"].astype(np.int64)
        subjects = data["subjects"].astype(np.int64)
        actions = data["actions"] if "actions" in data.files else None
        return {
            "source_file": consolidated_file,
            "poses": poses,
            "labels": labels,
            "subjects": subjects,
            "actions": actions,
        }

    def load(self, src_dir="./", dst_dir="./loaded"):
        src_path = Path(src_dir).expanduser().resolve()
        dst_path = Path(dst_dir).expanduser().resolve()
        parsed = self.parse(src_path)
        poses = parsed["poses"]
        labels = parsed["labels"]
        subjects = parsed["subjects"]
        actions = parsed["actions"]
        source_file = parsed["source_file"]
        source_name = source_file.name.lower()
        pose_representation = "raw_angles" if "raw_angles" in source_name else "xyz"

        if not (len(poses) == len(labels) == len(subjects)):
            raise ValueError("poses, labels, and subjects must have the same length.")

        dst_path.mkdir(parents=True, exist_ok=True)

        split_to_subjects = {
            "train": {1, 5, 6, 7, 8},
            "val": {9},
            "test": {11},
        }

        summary = {
            "input_file": str(source_file),
            "output_dir": str(dst_path),
            "num_total_sequences": int(len(poses)),
            "splits": {},
        }

        for split_name, split_subjects in split_to_subjects.items():
            mask = np.isin(subjects, list(split_subjects))
            split_poses = poses[mask]
            split_labels = labels[mask]
            split_subjects_arr = subjects[mask]
            split_actions = actions[mask] if actions is not None else None

            self._write_split(
                output_file=dst_path / f"{split_name}.npz",
                poses=split_poses,
                labels=split_labels,
                subjects=split_subjects_arr,
                actions=split_actions,
                pose_representation=pose_representation,
            )

            summary["splits"][split_name] = {
                "num_sequences": int(split_labels.shape[0]),
                "subjects": sorted(split_subjects),
            }

        return summary

    def _resolve_consolidated_path(self, src_path: Path) -> Path:
        if src_path.is_file():
            return src_path

        candidates = [
            src_path / "consolidated_raw_angles.npz",
            src_path / "consolidated.npz",
        ]
        for path in candidates:
            if path.exists():
                return path

        raise FileNotFoundError(
            "Could not find a consolidated Human3.6M npz. "
            f"Checked: {[str(c) for c in candidates]}"
        )

    def _write_split(
        self,
        output_file: Path,
        poses,
        labels,
        subjects,
        actions,
        pose_representation: str = "xyz",
    ):
        # Keep raw Cartesian poses in split files.
        # NOTE:
        # Per-joint z-score normalization is useful for some training setups,
        # but it distorts absolute body geometry and makes posture visualization
        # look non-human. We therefore store unnormalized poses here and leave
        # normalization as a downstream (optional) training-time step.
        raw_poses = poses.copy()

        save_kwargs = {
            "poses": raw_poses,
            "labels": labels.astype(np.int64),
            "subjects": subjects.astype(np.int64),
            "pose_representation": np.array([pose_representation]),
        }
        if actions is not None:
            save_kwargs["actions"] = actions
        np.savez_compressed(output_file, **save_kwargs)