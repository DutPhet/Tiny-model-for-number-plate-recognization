"""Per-track EMA class stabilizer using relative vehicle-box area (§3.1D)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from edge_alpr.types import VEHICLE_CLASSES


class ClassStabilizer:
    """Keep a smoothed four-class score vector and a hysteretic displayed class."""

    def __init__(
        self,
        config: Mapping[str, Any] | None = None,
        *,
        lambda_ema: float | None = None,
        switch_ratio: float | None = None,
        class_names: Sequence[str] = VEHICLE_CLASSES,
    ) -> None:
        values = dict(config or {})
        self.lambda_ema = float(
            lambda_ema if lambda_ema is not None else values.get("lambda_ema", values.get("lambda", 0.8))
        )
        self.switch_ratio = float(
            switch_ratio if switch_ratio is not None else values.get("switch_ratio", 1.3)
        )
        self.class_names = tuple(class_names)
        if len(self.class_names) != 4 or len(set(self.class_names)) != 4:
            raise ValueError("ClassStabilizer yêu cầu đúng 4 tên lớp duy nhất")
        if not 0.0 <= self.lambda_ema <= 1.0:
            raise ValueError("lambda_ema phải thuộc [0, 1]")
        if self.switch_ratio < 1.0:
            raise ValueError("switch_ratio phải >= 1")
        self._scores: dict[int, np.ndarray] = {}
        self._current_cls: dict[int, int] = {}

    @staticmethod
    def _area_weight(box_xyxy: np.ndarray, frame_hw: tuple[int, int]) -> float:
        box = np.asarray(box_xyxy, dtype=np.float64)
        if box.shape != (4,) or not np.isfinite(box).all():
            raise ValueError("box_xyxy phải là vector hữu hạn shape (4,)")
        frame_h, frame_w = int(frame_hw[0]), int(frame_hw[1])
        if frame_h <= 0 or frame_w <= 0:
            raise ValueError("frame_hw phải có kích thước dương theo thứ tự (H, W)")
        width = max(0.0, float(box[2] - box[0]))
        height = max(0.0, float(box[3] - box[1]))
        area_rel = float(np.clip((width * height) / float(frame_h * frame_w), 1e-6, 1.0))
        return float(np.sqrt(area_rel))

    def update(
        self,
        track_id: int,
        cls_id: int,
        score: float,
        box_xyxy: np.ndarray,
        frame_hw: tuple[int, int],
    ) -> tuple[str, float]:
        """Add fresh detection evidence and return ``(stable_name, class_conf)``."""
        tid, class_index = int(track_id), int(cls_id)
        if not 0 <= class_index < len(self.class_names):
            raise ValueError(f"cls_id ngoài miền [0, 3]: {class_index}")
        confidence = float(score)
        if not np.isfinite(confidence):
            raise ValueError("score phải hữu hạn")
        evidence = confidence * self._area_weight(box_xyxy, frame_hw)
        current_scores = self._scores.get(tid)
        if current_scores is None:
            current_scores = np.zeros((len(self.class_names),), dtype=np.float64)
            current_scores[class_index] = evidence
            current_class = class_index
        else:
            current_class = self._current_cls[tid]
            one_hot = np.zeros((len(self.class_names),), dtype=np.float64)
            one_hot[class_index] = evidence
            current_scores = (
                self.lambda_ema * current_scores + (1.0 - self.lambda_ema) * one_hot
            ).astype(np.float64, copy=False)

            candidate = int(np.argmax(current_scores))
            if (
                candidate != current_class
                and current_scores[candidate] >= self.switch_ratio * current_scores[current_class]
            ):
                current_class = candidate

        self._scores[tid] = current_scores
        self._current_cls[tid] = current_class
        total = float(np.sum(current_scores, dtype=np.float64))
        class_conf = float(current_scores[current_class] / total) if total > 0.0 else 0.0
        return self.class_names[current_class], class_conf

    def get(self, track_id: int) -> tuple[str, float]:
        """Return the current stable class and its share of accumulated evidence."""
        tid = int(track_id)
        if tid not in self._scores:
            raise KeyError(f"Không có trạng thái ClassStabilizer cho track_id={tid}")
        scores = self._scores[tid]
        total = float(np.sum(scores, dtype=np.float64))
        current = self._current_cls[tid]
        confidence = float(scores[current] / total) if total > 0.0 else 0.0
        return self.class_names[current], confidence

    def remove(self, track_id: int) -> None:
        """Forget a removed track."""
        tid = int(track_id)
        self._scores.pop(tid, None)
        self._current_cls.pop(tid, None)

    def on_track_removed(self, track_id: int) -> None:
        """Backward-compatible alias used by older tracker integrations."""
        self.remove(track_id)

    def scores_for(self, track_id: int) -> np.ndarray | None:
        """Return a defensive copy of a track's EMA scores for diagnostics/tests."""
        scores = self._scores.get(int(track_id))
        return None if scores is None else scores.copy()

