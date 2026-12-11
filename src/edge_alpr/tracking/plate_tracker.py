"""Associate tiled M2 plate observations in source pixels and vote on M3 readings."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from edge_alpr.assignment import linear_sum_assignment
from edge_alpr.plate.rules import PlateValidationResult, format_plate_display
from edge_alpr.types import Detection, PLATE_LAYOUTS, TrackResult
from edge_alpr.zones import is_in_capture_zone


@dataclass(slots=True)
class PlateSighting:
    plate: Detection
    reading: PlateValidationResult | None
    ocr_conf_mean: float
    sharpness: float
    ocr_conf_min: float = 0.0
    raw_text: str | None = None

    def vehicle_class(self) -> str:
        reading = self.reading
        if reading is None or not reading.valid:
            return "unknown"
        two_line = self.plate.cls_id == 1
        if two_line and len(reading.clean) == 7 and "ONE_LETTER" in reading.shapes:
            return "unknown"
        # An eight-character ONE_LETTER plate also matches the old motorcycle
        # regex; use layout to resolve that overlap.
        if not two_line and "ONE_LETTER" in reading.shapes:
            return "car"
        if ("MOTO_OLD" in reading.shapes or "MOTO_NEW" in reading.shapes
                or (two_line and (len(reading.clean) == 9 or "TWO_LETTER" in reading.shapes))):
            return "motorcycle"
        return "car" if "TWO_LETTER" in reading.shapes else "unknown"


@dataclass(slots=True)
class _Votes:
    square_incompatible: bool = False
    count: int = 0
    weight: float = 0.0
    vehicle_class: str = "unknown"
    raw_text: str | None = None


def _center(box: np.ndarray) -> np.ndarray:
    return (box[..., :2] + box[..., 2:]) * 0.5


@dataclass(slots=True)
class FullFramePlateTrack:
    track_id: int
    plate_box_xyxy: np.ndarray
    last_seen: float
    sighting: PlateSighting
    velocity: np.ndarray | None = None
    candidates: dict[str, _Votes] = field(default_factory=dict)
    plate_text: str | None = None
    is_locked: bool = False
    best_locked_quality: float = 0.0
    last_ocr_ts: float = float("-inf")
    snapshot_score: float | None = None

    def displacement(self, ts: float) -> np.ndarray:
        if self.velocity is None:
            return np.zeros(2, dtype=np.float32)
        return self.velocity * max(0.0, ts - self.last_seen)

    def observe(self, sighting: PlateSighting, ts: float) -> None:
        box = sighting.plate.box_xyxy
        dt = ts - self.last_seen
        shift = self.displacement(ts)
        if dt > 1e-6:
            measured = (_center(box) - _center(self.sighting.plate.box_xyxy)) / dt
            self.velocity = measured if self.velocity is None else 0.65 * measured + 0.35 * self.velocity
        predicted = self.plate_box_xyxy + np.tile(shift, 2)
        smoothed = 0.65 * box + 0.35 * predicted
        # Bound the filter lag after a sudden turn or first fast displacement.
        tolerance = np.tile(np.maximum(1.0, 0.15 * (box[2:] - box[:2])), 2)
        self.plate_box_xyxy = np.clip(smoothed, box - tolerance, box + tolerance)
        self.sighting = sighting
        self.last_seen = ts

    def vote(self, tracker: FullFramePlateTracker) -> None:
        seen = self.sighting
        self.snapshot_score = None
        if seen.plate.cls_id == 1:
            for text in [key for key, votes in self.candidates.items() if votes.square_incompatible]:
                del self.candidates[text]
                if self.plate_text == text:
                    self.plate_text = None
                    self.is_locked = False
                    self.best_locked_quality = 0.0
        reading = seen.reading
        if reading is None or not reading.valid or not seen.ocr_conf_mean >= tracker.min_ocr_conf_mean:
            return
        if (seen.plate.cls_id == 1 and len(reading.clean) == 7
                and "ONE_LETTER" in reading.shapes):
            return
        sharp_factor = min(2.0, max(0.5, seen.sharpness / 100.0))
        quality = seen.ocr_conf_mean * sharp_factor * reading.correction_mult
        fast = seen.ocr_conf_mean >= 0.85 and seen.ocr_conf_min >= 0.70 and seen.sharpness >= tracker.min_sharpness
        if self.is_locked and reading.clean != self.plate_text:
            improvement = max(0.08, 0.15 * self.best_locked_quality)
            if not fast or quality < self.best_locked_quality + improvement:
                return
            self.plate_text = reading.clean

        vote = self.candidates.setdefault(reading.clean, _Votes())
        vote.square_incompatible = len(reading.clean) == 7 and "ONE_LETTER" in reading.shapes
        vote.count += 1
        vote.weight += quality
        vote.raw_text = seen.raw_text
        vote.vehicle_class = seen.vehicle_class()
        if not self.is_locked:
            best_text = max(self.candidates, key=lambda text: self.candidates[text].weight)
            best = self.candidates[best_text]
            if seen.ocr_conf_mean >= 0.70 or best.count > 1:
                self.plate_text = best_text
            second = max((v.weight for text, v in self.candidates.items() if text != best_text), default=0.0)
            normal = best.count >= max(2, tracker.min_votes) and best.weight / best.count >= tracker.min_avg_score
            if (best_text == reading.clean and best.weight >= tracker.margin_ratio * second
                    and (fast or normal)):
                self.is_locked = True
                self.plate_text = best_text
        if self.is_locked and reading.clean == self.plate_text:
            self.snapshot_score = quality
            self.best_locked_quality = max(self.best_locked_quality, quality)

    def result(self, frame_hw, capture_polygon, rules) -> TrackResult:
        vote = self.candidates.get(self.plate_text)
        vehicle_class = vote.vehicle_class if vote else "unknown"
        return TrackResult(
            track_id=self.track_id,
            in_zone=not capture_polygon or is_in_capture_zone(self.plate_box_xyxy, capture_polygon, frame_hw),
            vehicle_box_xyxy=None, vehicle_class=vehicle_class, class_conf=0.0,
            is_coasting=False, time_since_update_sec=0.0, plate_expected=True,
            plate_text=self.plate_text, raw_text=vote.raw_text if vote else None,
            plate_display=format_plate_display(self.plate_text, vehicle_class, rules) if self.plate_text else None,
            is_locked=self.is_locked, votes=vote.count if vote else 0, vote_score=vote.weight if vote else 0.0,
            plate_layout=PLATE_LAYOUTS[self.sighting.plate.cls_id], plate_box_is_estimated=False,
            plate_box_xyxy=self.plate_box_xyxy.copy(), observed_plate_box_xyxy=self.sighting.plate.box_xyxy,
            snapshot_score=self.snapshot_score,
        )


def _match(tracks: Sequence[FullFramePlateTrack], sightings: Sequence[PlateSighting],
           ts: float) -> dict[int, FullFramePlateTrack]:
    if not tracks or not sightings:
        return {}
    old = np.stack([t.sighting.plate.box_xyxy for t in tracks])
    new = np.stack([s.plate.box_xyxy for s in sightings])
    predictions = _center(old) + np.stack([t.displacement(ts) for t in tracks])
    distance = np.linalg.norm(predictions[:, None] - _center(new)[None, :], axis=-1)
    gate = np.maximum(90.0, 2.2 * np.linalg.norm(old[:, 2:] - old[:, :2], axis=-1))
    eligible = distance <= gate[:, None]
    costs = distance / gate[:, None]
    # Prefer corroborated OCR when nearby trajectories cross; an OCR error
    # must still be able to match its spatial trajectory.
    for j, sighting in enumerate(sightings):
        if sighting.reading and sighting.reading.valid and sighting.ocr_conf_mean >= .70:
            for i, track in enumerate(tracks):
                if track.plate_text == sighting.reading.clean:
                    costs[i, j] -= 0.3
    rows, cols = linear_sum_assignment(np.where(eligible, costs, 1e6))
    return {int(col): tracks[row] for row, col in zip(rows, cols) if eligible[row, col]}


class FullFramePlateTracker:
    def __init__(self, cfg: Mapping[str, Any], rules: Mapping[str, Any]) -> None:
        self.ttl = float(cfg["track_ttl_sec"])
        self.min_votes = int(cfg["lock_min_votes"])
        self.min_avg_score = float(cfg["lock_min_avg_score"])
        self.min_ocr_conf_mean = float(cfg.get("min_ocr_conf_mean", 0.50))
        self.min_sharpness = float(cfg.get("min_sharpness", 25.0))
        self.margin_ratio = float(cfg.get("lock_margin_ratio", 1.3))
        self.rules = rules
        self.tracks: dict[int, FullFramePlateTrack] = {}
        self._next_id = 1

    def reset(self) -> None:
        self.tracks.clear()
        self._next_id = 1

    def update(self, sightings: Sequence[PlateSighting], ts: float, frame_hw: tuple[int, int],
               capture_polygon: list[list[float]] | None = None) -> list[TrackResult]:
        self.tracks = {key: t for key, t in self.tracks.items() if ts - t.last_seen <= self.ttl}
        matches = _match(list(self.tracks.values()), sightings, ts)
        visible = []
        for index, sighting in enumerate(sightings):
            track = matches.get(index)
            if track is None:
                track = FullFramePlateTrack(self._next_id, sighting.plate.box_xyxy.copy(), ts, sighting)
                self.tracks[self._next_id] = track
                self._next_id += 1
            else:
                track.observe(sighting, ts)
            if sighting.reading is not None:
                track.last_ocr_ts = ts
            track.vote(self)
            visible.append(track.result(frame_hw, capture_polygon, self.rules))
        return sorted(visible, key=lambda result: result.track_id)
