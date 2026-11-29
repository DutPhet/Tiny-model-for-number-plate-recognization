"""Top-K fresh ROI selection and per-track retry cooldown (§3.2D)."""

from __future__ import annotations

import math
from typing import Any


class PrioritySelector:
    """Apply the five eligibility gates, then rank by the specified S_prio."""

    def __init__(self, cfg_priority: dict[str, Any]) -> None:
        self.cfg_priority = cfg_priority
        self._miss_streak: dict[int, int] = {}
        self._cooldown_until: dict[int, float] = {}

    def record_miss(self, track_id: int) -> int:
        """Record an unsuccessful M2 attempt and return the new consecutive count."""
        track_id = int(track_id)
        self._miss_streak[track_id] = self._miss_streak.get(track_id, 0) + 1
        return self._miss_streak[track_id]

    def record_success(self, track_id: int) -> None:
        """A valid plate observation breaks the consecutive miss streak."""
        self._miss_streak[int(track_id)] = 0
        self._cooldown_until.pop(int(track_id), None)

    def miss_streak(self, track_id: int) -> int:
        return self._miss_streak.get(int(track_id), 0)

    def compute_priority_score(
        self,
        box_xyxy: tuple[float, float, float, float],
        y2_raw: float,
        frame_hw: tuple[int, int],
    ) -> float:
        """Compute S_prio using raw bottom, area and horizontal center (§3.2D)."""
        h, w = (int(v) for v in frame_hw)
        if h <= 0 or w <= 0:
            raise ValueError("frame_hw phải có kích thước dương")
        x1, y1, x2, y2 = (float(v) for v in box_xyxy)
        bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
        cx = (x1 + x2) * 0.5
        bottom_score = min(1.0, max(0.0, float(y2_raw) / h))
        area_score = math.sqrt(min(1.0, max(0.0, bw * bh / (w * h))))
        center_score = 1.0 - min(1.0, abs(cx - 0.5 * w) / (0.5 * w))
        weights = self.cfg_priority.get("weights", {})
        return float(
            float(weights.get("y2", 0.50)) * bottom_score
            + float(weights.get("area", 0.35)) * area_score
            + float(weights.get("center", 0.15)) * center_score
        )

    @staticmethod
    def _track_box(track: dict[str, Any]) -> tuple[float, float, float, float] | None:
        box = track.get("box_xyxy", track.get("vehicle_box_xyxy"))
        if box is None or len(box) != 4:
            return None
        return tuple(float(v) for v in box)

    @staticmethod
    def _class_name(track: dict[str, Any]) -> str:
        return str(track.get("vehicle_class", track.get("class_name", "")))

    def _cooldown_gate(self, track_id: int, track: dict[str, Any], timestamp_sec: float) -> bool:
        class_name = self._class_name(track)
        thresholds = self.cfg_priority.get("max_consecutive_misses", {})
        default_threshold = 6 if class_name == "motorcycle" else 10
        limit = int(thresholds.get(class_name, default_threshold))
        streak = max(self._miss_streak.get(track_id, 0), int(track.get("miss_streak", 0)))
        self._miss_streak[track_id] = streak

        if track_id in self._cooldown_until:
            if timestamp_sec < self._cooldown_until[track_id]:
                return False
            self._cooldown_until.pop(track_id, None)

        if streak >= limit:
            cooldown = float(self.cfg_priority.get("retry_cooldown_sec", 1.0))
            decay = float(self.cfg_priority.get("miss_streak_decay", 0.5))
            self._miss_streak[track_id] = int(math.floor(streak * decay))
            track["miss_streak"] = self._miss_streak[track_id]
            self._cooldown_until[track_id] = timestamp_sec + cooldown
            return False
        return True

    def select_top_k(
        self,
        tracks: list[dict[str, Any]],
        locked_ids: set[int],
        running_ids: set[int],
        timestamp_sec: float,
        frame_hw: tuple[int, int],
        *,
        single_shot: bool = False,
    ) -> list[tuple[dict[str, Any], float]]:
        """Filter locked/small/coasting/cooldown/running tracks and return Top-K."""
        h, w = (int(v) for v in frame_hw)
        if h <= 0 or w <= 0:
            raise ValueError("frame_hw phải có kích thước dương")
        k = int(
            self.cfg_priority.get("single_image_max_k", 4)
            if single_shot
            else self.cfg_priority.get("k", 2)
        )
        if k <= 0:
            return []
        min_w = float(self.cfg_priority.get("min_box_w_ratio", 0.08)) * w
        min_h = float(self.cfg_priority.get("min_box_h_ratio", 0.08)) * h
        candidates: list[tuple[dict[str, Any], float]] = []

        for track in tracks:
            track_id = int(track.get("track_id", -1))
            if track_id < 0 or track_id in locked_ids:
                continue
            if track_id in running_ids:
                continue
            box = self._track_box(track)
            if box is None:
                continue
            x1, y1, x2, y2 = box
            if x2 - x1 < min_w or y2 - y1 < min_h:
                continue
            fresh = bool(track.get("fresh_detection", track.get("time_since_update_sec", 0.0) == 0.0))
            if not fresh:
                continue
            if not self._cooldown_gate(track_id, track, float(timestamp_sec)):
                continue
            y2_raw = float(track.get("y2_raw", y2))
            score = self.compute_priority_score(box, y2_raw, (h, w))
            candidates.append((track, score))

        candidates.sort(key=lambda pair: (-pair[1], int(pair[0].get("track_id", -1))))
        return candidates[:k]

    def on_track_removed(self, track_id: int) -> None:
        """Discard retry state with the tracker lifecycle callback."""
        track_id = int(track_id)
        self._miss_streak.pop(track_id, None)
        self._cooldown_until.pop(track_id, None)
