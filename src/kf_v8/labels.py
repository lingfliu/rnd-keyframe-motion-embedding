"""Semantic keyframe label store.

Marks are human labels on full Human3.6M xyz clips. They are not detector
output and must not be written by ``extract_keys``. Times are absolute
frame indices in the source clip (12.5 fps).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from data_utils import load_split_npz

SCHEMA_VERSION = 1
KINDS: tuple[str, ...] = (
    "contact",
    "sit_stand",
    "reach",
    "turn",
    "inflection",
    "other",
)
KIND_ZH: dict[str, str] = {
    "contact": "脚落地/离地",
    "sit_stand": "坐下/站起",
    "reach": "伸手",
    "turn": "转身",
    "inflection": "其他折点",
    "other": "其他",
}
STATUSES: tuple[str, ...] = ("empty", "partial", "done", "skipped")


def clip_id(*, split: str, seq_index: int, subject: int, action: str, source_name: str) -> str:
    return f"{split}|{int(seq_index)}|{int(subject)}|{action}|{source_name}"


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def empty_store(*, data_root: str, split: str) -> dict[str, Any]:
    return {
        "version": SCHEMA_VERSION,
        "data_root": str(data_root),
        "split": str(split),
        "fps": 12.5,
        "kinds": list(KINDS),
        "clips": {},
    }


def load_store(path: str | Path) -> dict[str, Any]:
    p = Path(path).expanduser()
    if not p.exists():
        return empty_store(data_root="", split="")
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{p}: expected a JSON object")
    raw.setdefault("version", SCHEMA_VERSION)
    raw.setdefault("clips", {})
    raw.setdefault("kinds", list(KINDS))
    raw.setdefault("fps", 12.5)
    return raw


def save_store(path: str | Path, store: dict[str, Any]) -> None:
    p = Path(path).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(store, indent=2, ensure_ascii=False) + "\n"
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(payload, encoding="utf-8")
    tmp.replace(p)


def clip_record(
    *,
    split: str,
    seq_index: int,
    subject: int,
    action: str,
    source_name: str,
    n_frames: int,
    marks: list[dict[str, Any]] | None = None,
    status: str = "empty",
    annotator: str = "",
) -> dict[str, Any]:
    if status not in STATUSES:
        raise ValueError(f"unknown status {status!r}")
    cid = clip_id(
        split=split,
        seq_index=seq_index,
        subject=subject,
        action=action,
        source_name=source_name,
    )
    cleaned = _clean_marks(marks or [])
    return {
        "clip_id": cid,
        "split": split,
        "seq_index": int(seq_index),
        "subject": int(subject),
        "action": str(action),
        "source_name": str(source_name),
        "n_frames": int(n_frames),
        "marks": cleaned,
        "status": status,
        "annotator": str(annotator),
        "updated_at": utc_now(),
    }


def _clean_marks(marks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[tuple[int, str]] = set()
    for raw in marks:
        t = int(raw["t"])
        kind = str(raw.get("kind", "other"))
        if kind not in KINDS:
            kind = "other"
        key = (t, kind)
        if key in seen:
            continue
        seen.add(key)
        out.append({"t": t, "kind": kind, "note": str(raw.get("note", ""))})
    out.sort(key=lambda m: (int(m["t"]), str(m["kind"])))
    return out


def upsert_clip(store: dict[str, Any], record: dict[str, Any]) -> None:
    record = dict(record)
    record["marks"] = _clean_marks(record.get("marks") or [])
    record["updated_at"] = utc_now()
    if not record.get("status") or record["status"] not in STATUSES:
        record["status"] = "partial" if record["marks"] else "empty"
    store.setdefault("clips", {})[record["clip_id"]] = record


def marks_at(record: dict[str, Any] | None, t: int) -> list[dict[str, Any]]:
    if not record:
        return []
    return [m for m in record.get("marks", []) if int(m["t"]) == int(t)]


def add_mark(record: dict[str, Any], t: int, kind: str, note: str = "") -> dict[str, Any]:
    marks = list(record.get("marks") or [])
    marks.append({"t": int(t), "kind": kind, "note": note})
    record["marks"] = _clean_marks(marks)
    if record.get("status") in (None, "empty"):
        record["status"] = "partial"
    record["updated_at"] = utc_now()
    return record


def remove_marks_at(record: dict[str, Any], t: int, kind: str | None = None) -> dict[str, Any]:
    kept = []
    for m in record.get("marks") or []:
        if int(m["t"]) != int(t):
            kept.append(m)
            continue
        if kind is not None and str(m["kind"]) != kind:
            kept.append(m)
    record["marks"] = _clean_marks(kept)
    if not record["marks"] and record.get("status") == "partial":
        record["status"] = "empty"
    record["updated_at"] = utc_now()
    return record


def load_split_clips(data_root: str | Path, split: str) -> list[dict[str, Any]]:
    """One catalog entry per source sequence (not windowed)."""
    root = Path(data_root).expanduser().resolve()
    poses, labels = load_split_npz(root, split)
    payload = np_load(root / f"{split}.npz")
    actions = _as_str_list(payload, "actions", labels, prefix="class_")
    subjects = _as_int_list(payload, "subjects", labels, fill=0)
    sources = _as_str_list(payload, "source_names", labels, prefix="seq_")
    clips: list[dict[str, Any]] = []
    for i, pose in enumerate(poses):
        x = pose
        clips.append(
            {
                "split": split,
                "seq_index": i,
                "subject": int(subjects[i]) if i < len(subjects) else 0,
                "action": actions[i] if i < len(actions) else f"class_{int(labels[i])}",
                "source_name": sources[i] if i < len(sources) else f"seq_{i}",
                "n_frames": int(x.shape[0]),
                "pose": x,
            }
        )
    return clips


def np_load(path: Path):
    import numpy as np

    return np.load(path, allow_pickle=True)


def _as_str_list(payload, key: str, labels, *, prefix: str) -> list[str]:
    if key in payload.files:
        return [str(a) for a in payload[key].tolist()]
    return [f"{prefix}{int(i)}" for i in labels.tolist()]


def _as_int_list(payload, key: str, labels, *, fill: int) -> list[int]:
    if key in payload.files:
        return [int(s) for s in payload[key].tolist()]
    return [int(fill) for _ in labels.tolist()]


def progress(store: dict[str, Any], catalog: list[dict[str, Any]]) -> dict[str, int]:
    clips = store.get("clips") or {}
    counts = {s: 0 for s in STATUSES}
    counts["total"] = len(catalog)
    for item in catalog:
        cid = clip_id(
            split=item["split"],
            seq_index=item["seq_index"],
            subject=item["subject"],
            action=item["action"],
            source_name=item["source_name"],
        )
        rec = clips.get(cid)
        status = str(rec["status"]) if rec else "empty"
        if status not in counts:
            status = "empty"
        counts[status] += 1
    return counts
