"""Shared repo paths and video-id manifest helpers for dataset preparation."""

from __future__ import annotations

import math
from pathlib import Path
import random
from typing import Any


ROOT = Path(__file__).resolve().parents[2]


def _resolve(path: str | Path) -> Path:
    value = Path(path).expanduser()
    return value.resolve() if value.is_absolute() else (ROOT / value).resolve()


def _split_by_video_id(
    rows: list[dict[str, str]],
    *,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> dict[str, list[dict[str, str]]]:
    """Assign complete video groups to train/val/test while approximating sample ratios."""
    if any(not math.isfinite(value) or value < 0.0 for value in ratios) or not math.isclose(sum(ratios), 1.0, abs_tol=1e-8):
        raise ValueError("train/val/test ratios must be non-negative and sum to 1")
    groups: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        video_id = str(row.get("video_id", "")).strip()
        if not video_id:
            raise ValueError(f"Thiếu video_id cho mẫu {row.get('image', '')!r}")
        groups.setdefault(video_id, []).append(row)
    if len(groups) < 3:
        raise ValueError("Chia train/val/test theo video_id cần ít nhất 3 video_id khác nhau")

    names = ("train", "val", "test")
    active = [index for index, ratio in enumerate(ratios) if ratio > 0.0]
    if len(groups) < len(active):
        raise ValueError("Cần ít nhất một video_id cho mỗi split có tỷ lệ lớn hơn 0")
    targets = [len(rows) * ratio for ratio in ratios]
    counts = [0, 0, 0]
    result: dict[str, list[dict[str, str]]] = {name: [] for name in names}
    rng = random.Random(seed)
    tie_order = list(groups)
    rng.shuffle(tie_order)
    rank = {video_id: index for index, video_id in enumerate(tie_order)}
    ordered = sorted(groups, key=lambda video_id: (-len(groups[video_id]), rank[video_id]))

    for group_index, video_id in enumerate(ordered):
        remaining_groups = len(ordered) - group_index
        empty = [index for index in active if not result[names[index]]]
        eligible = empty if remaining_groups == len(empty) else active
        group_size = len(groups[video_id])

        def cost(split_index: int) -> tuple[float, int]:
            projected = list(counts)
            projected[split_index] += group_size
            score = sum(((projected[index] - targets[index]) / max(targets[index], 1.0)) ** 2 for index in range(3))
            return score, split_index

        selected = min(eligible, key=cost)
        result[names[selected]].extend(groups[video_id])
        counts[selected] += group_size
    return result


def _normalize_manifest_image(value: str, image_root: Path | None) -> str:
    path = Path(value).expanduser()
    if path.is_absolute() and image_root is not None:
        try:
            return path.resolve().relative_to(image_root.resolve()).as_posix()
        except ValueError:
            return path.resolve().as_posix()
    return path.as_posix()


def _load_video_id_manifest(path: str | Path | None, image_root: Path | None = None) -> dict[str, str]:
    if path is None:
        return {}
    source = _resolve(path)
    if not source.is_file():
        raise FileNotFoundError(f"Không tìm thấy manifest video_id: {source}")
    result: dict[str, str] = {}
    for line_no, line in enumerate(source.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split("\t")
        if len(fields) != 2 or not fields[0].strip() or not fields[1].strip():
            raise ValueError(f"{source}:{line_no}: cần image_path<TAB>video_id")
        result[_normalize_manifest_image(fields[0].strip(), image_root)] = fields[1].strip()
    return result


def _infer_video_id(image_ref: str) -> str | None:
    path = Path(image_ref)
    if path.is_absolute():
        parent = path.parent.name
        return parent if parent and parent.lower() not in {"images", "all", "train", "val", "test"} else None
    parts = path.parts
    if len(parts) >= 2:
        return str(parts[0])
    return None
