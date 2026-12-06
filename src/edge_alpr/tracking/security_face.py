"""Short-lived, independent face tracking for security-mode anonymization."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from edge_alpr.assignment import linear_sum_assignment
from edge_alpr.types import SecurityFaceBox


@dataclass(slots=True)
class _FaceTrack:
    face_id: int
    box_xyxy: np.ndarray
    conf: float
    last_seen_ts: float


class SecurityFaceTracker:
    """Associate full-frame face detections by IoU and smooth boxes with EMA."""

    def __init__(
        self,
        cfg: Mapping[str, Any] | None = None,
        *,
        iou_match_thresh: float | None = None,
        face_ttl_sec: float | None = None,
        ema_alpha: float | None = None,
    ) -> None:
        values = dict(cfg or {})
        self.iou_match_thresh = float(
            iou_match_thresh if iou_match_thresh is not None else values.get("iou_match_thresh", 0.30)
        )
        self.face_ttl_sec = float(
            face_ttl_sec if face_ttl_sec is not None else values.get("face_ttl_sec", 0.25)
        )
        self.ema_alpha = float(ema_alpha if ema_alpha is not None else values.get("ema_alpha", 0.60))
        if not math.isfinite(self.iou_match_thresh) or not 0.0 <= self.iou_match_thresh <= 1.0:
            raise ValueError("iou_match_thresh phải thuộc [0, 1]")
        if not math.isfinite(self.face_ttl_sec) or self.face_ttl_sec < 0.0:
            raise ValueError("face_ttl_sec phải hữu hạn và không âm")
        if not math.isfinite(self.ema_alpha) or not 0.0 <= self.ema_alpha <= 1.0:
            raise ValueError("ema_alpha phải thuộc [0, 1]")
        self._tracks: dict[int, _FaceTrack] = {}
        self._next_face_id = 1

    @staticmethod
    def _iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
        left_top = np.maximum(box_a[:2], box_b[:2])
        right_bottom = np.minimum(box_a[2:], box_b[2:])
        wh = np.maximum(right_bottom - left_top, 0.0)
        intersection = float(wh[0] * wh[1])
        area_a = float(np.prod(np.maximum(box_a[2:] - box_a[:2], 0.0)))
        area_b = float(np.prod(np.maximum(box_b[2:] - box_b[:2], 0.0)))
        union = area_a + area_b - intersection
        return intersection / union if union > 0.0 else 0.0

    @staticmethod
    def _unpack_detection(detection: Any) -> tuple[np.ndarray, float] | None:
        if isinstance(detection, SecurityFaceBox):
            box, conf = detection.face_box_xyxy, detection.conf
        elif isinstance(detection, Mapping):
            box, conf = detection.get("face_box_xyxy", detection.get("box_xyxy")), detection.get("conf", 0.0)
        else:
            try:
                box, conf = detection
            except (TypeError, ValueError):
                box = getattr(
                    detection,
                    "face_box_xyxy",
                    getattr(detection, "box_xyxy", None),
                )
                conf = getattr(detection, "conf", getattr(detection, "score", 0.0))
        try:
            value = np.asarray(box, dtype=np.float64)
            confidence = float(conf)
        except (TypeError, ValueError):
            return None
        if value.shape != (4,) or not np.all(np.isfinite(value)) or not math.isfinite(confidence):
            return None
        if value[2] <= value[0] or value[3] <= value[1]:
            return None
        return value, confidence

    @property
    def tracks(self) -> dict[int, SecurityFaceBox]:
        """Return a defensive snapshot of active tracks, including confidence."""
        return {
            face_id: SecurityFaceBox(face_id, track.box_xyxy.astype(np.float32).copy(), track.conf)
            for face_id, track in self._tracks.items()
        }

    def update(
        self,
        detections: Sequence[Any] | None,
        now_ts: float,
        frame_hw: tuple[int, int] | None = None,
    ) -> list[SecurityFaceBox]:
        """Update tracks from ``(box_xyxy, conf)`` detections and return live boxes.

        Unmatched tracks remain marked as estimated through ``face_ttl_sec``.
        ``frame_hw`` is optional; when provided, new and estimated boxes are
        clipped to the current frame bounds.
        """
        timestamp = float(now_ts)
        if not math.isfinite(timestamp):
            raise ValueError("now_ts phải hữu hạn")
        height = width = None
        if frame_hw is not None:
            height, width = int(frame_hw[0]), int(frame_hw[1])
            if height <= 0 or width <= 0:
                raise ValueError("frame_hw phải có kích thước dương theo thứ tự (H, W)")

        for face_id, track in list(self._tracks.items()):
            if timestamp - track.last_seen_ts > self.face_ttl_sec:
                del self._tracks[face_id]

        boxes: list[np.ndarray] = []
        confidences: list[float] = []
        for item in (() if detections is None else detections):
            unpacked = self._unpack_detection(item)
            if unpacked is None:
                continue
            box, confidence = unpacked
            if height is not None and width is not None:
                box[[0, 2]] = np.clip(box[[0, 2]], 0.0, float(width))
                box[[1, 3]] = np.clip(box[[1, 3]], 0.0, float(height))
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            boxes.append(box)
            confidences.append(confidence)

        track_ids = sorted(self._tracks)
        matched_tracks: set[int] = set()
        matched_detections: set[int] = set()
        if track_ids and boxes:
            ious = np.asarray(
                [[self._iou(self._tracks[face_id].box_xyxy, box) for box in boxes] for face_id in track_ids],
                dtype=np.float64,
            )
            costs = 1.0 - ious
            costs[ious < self.iou_match_thresh] = 1e6
            rows, cols = linear_sum_assignment(costs)
            for row, col in zip(rows.tolist(), cols.tolist()):
                if ious[row, col] < self.iou_match_thresh:
                    continue
                face_id = track_ids[row]
                track = self._tracks[face_id]
                track.box_xyxy = (
                    self.ema_alpha * boxes[col] + (1.0 - self.ema_alpha) * track.box_xyxy
                )
                track.conf = confidences[col]
                track.last_seen_ts = timestamp
                matched_tracks.add(face_id)
                matched_detections.add(col)

        for index, (box, confidence) in enumerate(zip(boxes, confidences)):
            if index in matched_detections:
                continue
            face_id = self._next_face_id
            self._next_face_id += 1
            self._tracks[face_id] = _FaceTrack(face_id, box.copy(), confidence, timestamp)
            matched_tracks.add(face_id)

        results: list[SecurityFaceBox] = []
        for face_id in sorted(self._tracks):
            track = self._tracks[face_id]
            estimated = face_id not in matched_tracks
            box = track.box_xyxy.copy()
            if height is not None and width is not None:
                box[[0, 2]] = np.clip(box[[0, 2]], 0.0, float(width))
                box[[1, 3]] = np.clip(box[[1, 3]], 0.0, float(height))
            results.append(
                SecurityFaceBox(
                    face_id=face_id,
                    face_box_xyxy=np.asarray(box, dtype=np.float32),
                    conf=float(track.conf),
                    is_estimated=estimated,
                )
            )
        return results


__all__ = ["SecurityFaceTracker"]
