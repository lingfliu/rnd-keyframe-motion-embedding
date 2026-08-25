"""Audit and visualization of ``runs/human36m_parsed`` for KFNetV6.

The original ``src/dataloader/human36m.py`` loader only **splits** a consolidated
npz by subject. It does not convert angles to Cartesian coordinates. This package
re-reads those split files, measures whether they behave as millimetre xyz or as
Euler-like angles, and writes diagnostic figures.

CLI::

    PYTHONPATH=src python -m kf_v6.dataloader \\
        --data-root runs/human36m_parsed \\
        --out-dir runs/kf_v6/data_audit
"""

from kf_v6.dataloader.from_videopose import write_xyz_splits
from kf_v6.dataloader.inspect import audit_parsed_split, write_audit
from kf_v6.dataloader.load import ParsedSplit, load_parsed_split
from kf_v6.dataloader.visualize import visualize_parsed_split

__all__ = [
    "ParsedSplit",
    "audit_parsed_split",
    "load_parsed_split",
    "visualize_parsed_split",
    "write_audit",
    "write_xyz_splits",
]
