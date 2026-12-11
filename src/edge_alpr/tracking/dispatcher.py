"""Batched work selection for plate/OCR tasks."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence, Set
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from edge_alpr.types import NO_PLATE_VEHICLE_CLASSES, VEHICLE_CLASSES
from edge_alpr.zones import is_in_capture_zone


@dataclass(frozen=True, slots=True)
class DispatchDecision:
    """One track's tasks and priority, ready for a worker to crop from frame_full."""

    track_id: int
    tasks: frozenset[str]
    s_prio: float


def _section(cfg: Mapping[str, Any], name: str) -> dict[str, Any]:
    value = cfg.get(name, {})
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} phải là mapping")
    return dict(value)


def _normalize_ids(values: Set[int] | Sequence[int] | Mapping[int, Any] | None) -> set[int]:
    if values is None:
        return set()
    if isinstance(values, Mapping):
        return {int(key) for key, enabled in values.items() if bool(enabled)}
    return {int(value) for value in values}


class BatchDispatcher:
    """Select plate batches for a fresh traffic frame."""

    def __init__(self, cfg: Mapping[str, Any], provider: str | None = None) -> None:
        self.cfg = dict(cfg)
        self.camera_cfg = _section(self.cfg, "camera")
        self.view_mode = str(self.camera_cfg.get("view_mode", "both")).lower()
        if self.view_mode not in {"front", "rear", "both"}:
            raise ValueError("camera.view_mode phải là front, rear hoặc both")
        self.runtime_cfg = _section(self.cfg, "runtime")
        self.dispatcher_cfg = _section(self.cfg, "dispatcher")

        selected_provider = str(provider or self.runtime_cfg.get("provider", "auto")).lower()
        if selected_provider not in {"auto", "cuda", "cpu", "cudaexecutionprovider", "cpuexecutionprovider"}:
            raise ValueError("provider phải là auto, cuda hoặc cpu")
        raw_plate_batch = self.dispatcher_cfg.get("max_plate_batch", None)
        if raw_plate_batch is None or (isinstance(raw_plate_batch, str) and raw_plate_batch.lower() == "auto"):
            self.max_plate_batch = self._auto_plate_batch(selected_provider)
        else:
            self.max_plate_batch = self._validate_batch(raw_plate_batch, "dispatcher.max_plate_batch")
        self.no_plate_classes = frozenset(
            str(name) for name in self.dispatcher_cfg.get("no_plate_classes", NO_PLATE_VEHICLE_CLASSES)
        )
        if not self.no_plate_classes.issubset(set(VEHICLE_CLASSES)):
            raise ValueError("dispatcher.no_plate_classes phải thuộc VEHICLE_CLASSES")
        self.roi_pad_ratio = float(self.dispatcher_cfg.get("roi_pad_ratio", 0.08))
        if not math.isfinite(self.roi_pad_ratio) or not 0.0 <= self.roi_pad_ratio < 0.5:
            raise ValueError("dispatcher.roi_pad_ratio phải thuộc [0, 0.5)")
        self.plate_miss_limit = int(self.dispatcher_cfg.get("plate_miss_limit", 10))
        self.plate_cooldown_sec = float(self.dispatcher_cfg.get("plate_cooldown_sec", 1.0))
        if self.plate_miss_limit < 1:
            raise ValueError("dispatcher.plate_miss_limit phải dương")
        if not math.isfinite(self.plate_cooldown_sec) or self.plate_cooldown_sec < 0.0:
            raise ValueError("dispatcher.plate_cooldown_sec phải hữu hạn, không âm")

        self.plate_miss_streak: dict[int, int] = {}
        self.plate_cooldown_until: dict[int, float] = {}

    @staticmethod
    def _validate_batch(value: Any, name: str) -> int:
        if isinstance(value, bool):
            raise ValueError(f"{name} phải là số nguyên trong [1, 16]")
        try:
            batch = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} phải là số nguyên trong [1, 16]") from exc
        if batch != value or not 1 <= batch <= 16:
            raise ValueError(f"{name} phải là số nguyên trong [1, 16]")
        return batch

    @staticmethod
    def _auto_plate_batch(provider: str) -> int:
        if provider in {"cuda", "cudaexecutionprovider"}:
            return 8
        if provider in {"cpu", "cpuexecutionprovider"}:
            return 4
        try:
            import onnxruntime as ort

            providers = set(ort.get_available_providers())
        except ImportError:
            providers = set()
        return 8 if "CUDAExecutionProvider" in providers else 4

    @staticmethod
    def _track_value(track: Any, name: str, default: Any = None) -> Any:
        if isinstance(track, Mapping):
            return track.get(name, default)
        return getattr(track, name, default)

    @staticmethod
    def _timestamp(now_ts: float) -> float:
        value = float(now_ts)
        if not math.isfinite(value):
            raise ValueError("now_ts phải hữu hạn")
        return value

    @staticmethod
    def compute_priority(box_xyxy: np.ndarray, frame_hw: tuple[int, int]) -> float:
        box = np.asarray(box_xyxy, dtype=np.float64)
        if box.shape != (4,) or not np.all(np.isfinite(box)):
            raise ValueError("box_xyxy phải là vector hữu hạn shape (4,)")
        height, width = int(frame_hw[0]), int(frame_hw[1])
        if height <= 0 or width <= 0:
            raise ValueError("frame_hw phải có kích thước dương theo thứ tự (H, W)")
        box_w = max(0.0, float(box[2] - box[0]))
        box_h = max(0.0, float(box[3] - box[1]))
        y2_rel = float(np.clip(box[3] / height, 0.0, 1.0))
        area_rel = float(np.clip(box_w * box_h / float(width * height), 0.0, 1.0))
        return 0.60 * y2_rel + 0.40 * math.sqrt(area_rel)

    def is_plate_expected(self, vehicle_class: str, view_mode: str | None = None) -> bool:
        name = str(vehicle_class)
        view = str(view_mode or self.view_mode).lower()
        if view not in {"front", "rear", "both"}:
            raise ValueError("view_mode phải là front, rear hoặc both")
        return name not in self.no_plate_classes and not (name == "motorcycle" and view == "front")

    @staticmethod
    def _fresh(track: Any) -> bool:
        value = BatchDispatcher._track_value(track, "is_fresh", None)
        if value is None:
            value = BatchDispatcher._track_value(track, "fresh_detection", None)
        if value is None:
            value = not bool(BatchDispatcher._track_value(track, "is_coasting", False))
        return bool(value)

    @staticmethod
    def _track_box(track: Any) -> np.ndarray | None:
        value = BatchDispatcher._track_value(
            track,
            "vehicle_box_xyxy",
            BatchDispatcher._track_value(track, "box_xyxy", None),
        )
        try:
            box = np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError):
            return None
        if box.shape != (4,) or not np.all(np.isfinite(box)) or box[2] <= box[0] or box[3] <= box[1]:
            return None
        return box

    def select_jobs(
        self,
        tracks: Iterable[Any],
        locked_tracks: Set[int] | Sequence[int] | Mapping[int, Any],
        in_flight_track_ids: Set[int] | Sequence[int] | Mapping[int, Any],
        now_ts: float,
        frame_hw: tuple[int, int],
        capture_polygon: list[list[float]],
        view_mode: str,
    ) -> list[DispatchDecision]:
        """Select plate tasks for eligible vehicle tracks.

        The returned decisions are ordered by descending priority and then ID;
        the caller crops the associated vehicle ROI from the current full frame
        using :attr:`roi_pad_ratio`.
        """
        timestamp = self._timestamp(now_ts)
        height, width = int(frame_hw[0]), int(frame_hw[1])
        if height <= 0 or width <= 0:
            raise ValueError("frame_hw phải có kích thước dương theo (H, W)")
        view = str(view_mode).lower()
        if view not in {"front", "rear", "both"}:
            raise ValueError("view_mode phải là front, rear hoặc both")
        locked_ids = _normalize_ids(locked_tracks)
        in_flight_ids = _normalize_ids(in_flight_track_ids)

        # Store one row per eligible ID and rank plate jobs by priority.
        candidates: dict[int, tuple[float, set[str]]] = {}
        for track in tracks:
            if not bool(self._track_value(track, "confirmed", False)) or not self._fresh(track):
                continue
            track_id = int(self._track_value(track, "track_id"))
            if track_id in in_flight_ids:
                continue
            box = self._track_box(track)
            if box is None or not is_in_capture_zone(box, capture_polygon, (height, width)):
                continue
            vehicle_class = str(self._track_value(track, "vehicle_class", ""))
            priority = self.compute_priority(box, (height, width))
            tasks: set[str] = set()
            explicit_plate_expected = self._track_value(track, "plate_expected", None)
            expected = self.is_plate_expected(vehicle_class, view)
            if explicit_plate_expected is not None:
                expected = expected and bool(explicit_plate_expected)
            if (
                expected
                and track_id not in locked_ids
                and timestamp >= self.plate_cooldown_until.get(track_id, 0.0)
            ):
                tasks.add("plate")

            if tasks:
                candidates[track_id] = (priority, tasks)

        plate_ids = sorted(
            (track_id for track_id, (_, tasks) in candidates.items() if "plate" in tasks),
            key=lambda track_id: (-candidates[track_id][0], track_id),
        )[: self.max_plate_batch]
        selected: dict[int, set[str]] = {}
        for track_id in plate_ids:
            selected.setdefault(track_id, set()).add("plate")

        decisions = [
            DispatchDecision(track_id, frozenset(tasks), candidates[track_id][0])
            for track_id, tasks in selected.items()
        ]
        decisions.sort(key=lambda item: (-item.s_prio, item.track_id))
        return decisions

    def record_plate_miss(self, track_id: int, now_ts: float) -> None:
        """Advance the plate miss streak and open a cooldown at its limit."""
        tid, timestamp = int(track_id), self._timestamp(now_ts)
        misses = self.plate_miss_streak.get(tid, 0) + 1
        if misses >= self.plate_miss_limit:
            self.plate_cooldown_until[tid] = timestamp + self.plate_cooldown_sec
            misses = 0
        self.plate_miss_streak[tid] = misses

    def record_plate_hit(self, track_id: int) -> None:
        """Reset plate retry state after a successful plate read."""
        tid = int(track_id)
        self.plate_miss_streak[tid] = 0
        self.plate_cooldown_until.pop(tid, None)

    def on_track_removed(self, track_id: int) -> None:
        """Remove every dispatcher counter associated with a deleted track."""
        tid = int(track_id)
        self.plate_miss_streak.pop(tid, None)
        self.plate_cooldown_until.pop(tid, None)


__all__ = ["BatchDispatcher", "DispatchDecision"]
