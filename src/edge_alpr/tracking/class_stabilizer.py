"""Per-track EMA class stabilization using relative box area (§3.1D)."""

from __future__ import annotations

from typing import Any

import numpy as np


class ClassStabilizer:
    """Maintain six accumulated class scores and a hysteretic stable label."""

    def __init__(self, cfg_stabilizer: dict[str, Any], num_classes: int = 6) -> None:
        self.lam = float(cfg_stabilizer.get("lambda", 0.8))
        self.switch_ratio = float(cfg_stabilizer.get("switch_ratio", 1.3))
        self.num_classes = int(num_classes)
        if self.num_classes != 6:
            raise ValueError("ClassStabilizer v3.0 yêu cầu đúng 6 lớp phương tiện")
        if not 0.0 <= self.lam <= 1.0 or self.switch_ratio < 1.0:
            raise ValueError("lambda phải trong [0,1] và switch_ratio phải >= 1")
        self._scores: dict[int, np.ndarray] = {}
        self._current_cls: dict[int, int] = {}

    def update(self, track_id: int, cls_id: int, score: float, area_rel: float) -> tuple[int, float]:
        """Cập nhật `q` chỉ với fresh detection, trả `(stable_cls_id, class_conf)`."""
        track_id, cls_id = int(track_id), int(cls_id)
        score, area_rel = float(score), float(area_rel)
        if not 0 <= cls_id < self.num_classes:
            raise ValueError(f"cls_id ngoài miền [0,{self.num_classes - 1}]: {cls_id}")
        if not np.isfinite(score) or not np.isfinite(area_rel) or area_rel < 0.0:
            raise ValueError("score và area_rel phải hữu hạn, area_rel không âm")
        evidence = score * float(np.sqrt(area_rel))
        q = self._scores.get(track_id)
        if q is None:
            q = np.zeros((self.num_classes,), dtype=np.float64)
            current = cls_id
        else:
            current = self._current_cls[track_id]
        one_hot = np.zeros((self.num_classes,), dtype=np.float64)
        one_hot[cls_id] = evidence
        q = self.lam * q + (1.0 - self.lam) * one_hot

        candidate = int(np.argmax(q))
        if candidate != current and q[candidate] >= self.switch_ratio * q[current]:
            current = candidate
        total = float(q.sum())
        confidence = float(np.max(q) / total) if total > 0.0 else 0.0
        self._scores[track_id] = q
        self._current_cls[track_id] = current
        return current, confidence

    def scores_for(self, track_id: int) -> np.ndarray | None:
        """Trả bản sao vector `q` để quan sát trạng thái khi chẩn đoán."""
        scores = self._scores.get(int(track_id))
        return None if scores is None else scores.copy()

    def on_track_removed(self, track_id: int) -> None:
        """Xóa trạng thái lớp của track khi bị hủy (§3.2C)."""
        self._scores.pop(int(track_id), None)
        self._current_cls.pop(int(track_id), None)
