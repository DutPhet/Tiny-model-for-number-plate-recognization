"""Synthetic tests for Step 2B tracking and the v5 dispatcher."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from edge_alpr.config import load_config
from edge_alpr.assignment import _numpy_linear_sum_assignment, linear_sum_assignment
from edge_alpr.tracking.dispatcher import BatchDispatcher
from edge_alpr.tracking.tracker import DEFAULT_CLASS_PENALTY_PAIRS, VehicleTracker
from edge_alpr.types import Detection


_ROOT = Path(__file__).resolve().parents[1]


def _config() -> dict:
    return deepcopy(load_config(
        _ROOT / "configs" / "config.yaml", _ROOT / "configs" / "plate_rules.yaml"
    ).inference)


def _detection(box: tuple[float, float, float, float], cls_id: int, score: float = 0.9) -> Detection:
    return Detection(box_xyxy=box, score=score, cls_id=cls_id)


def test_tracker_default_class_penalties_preserve_near_class_identity() -> None:
    cfg = _config()
    cfg_tracker = cfg["tracker"]
    cfg_tracker.pop("class_penalty", None)
    tracker = VehicleTracker(cfg_tracker, cfg_runtime=cfg["runtime"])
    assert DEFAULT_CLASS_PENALTY_PAIRS["truck|bus"] == -0.05
    assert tracker._class_penalty(2, 3) == -0.05
    assert tracker._class_penalty(0, 2) == -0.10
    assert tracker._class_penalty(0, 3) == -0.10
    assert tracker._class_penalty(1, 2) == -0.60

    box = (280.0, 140.0, 360.0, 200.0)
    frame_hw = (360, 640)
    for frame_idx in range(3):
        visible = tracker.step([_detection(box, 2)], 1 / 30, frame_idx / 30, frame_hw)
    assert [row["track_id"] for row in visible] == [1]
    visible = tracker.step([_detection(box, 3)], 1 / 30, 3 / 30, frame_hw)
    assert [row["track_id"] for row in visible] == [1]


def test_motorcycle_detection_does_not_steal_car_track_id() -> None:
    cfg = _config()
    cfg["tracker"].pop("class_penalty", None)
    tracker = VehicleTracker(cfg["tracker"], cfg_runtime=cfg["runtime"])
    car_box = (280.0, 140.0, 360.0, 200.0)
    for frame_idx in range(3):
        tracker.step([_detection(car_box, 0)], 1 / 30, frame_idx / 30, (360, 640))
    tracks = tracker.step(
        [_detection(car_box, 1), _detection(car_box, 0)], 1 / 30, 3 / 30, (360, 640)
    )
    assert tracker._tracks[1].raw_cls_id == 0
    assert any(row["track_id"] == 1 and row["class_raw"] == "car" for row in tracks)
    assert tracker._next_id == 3


def test_tracker_supports_per_class_high_thresholds_for_dfine_only() -> None:
    cfg = _config()
    tracker_cfg = cfg["tracker"]
    tracker_cfg.update(
        low_thresh=0.22,
        high_thresh=0.35,
        per_class_high_thresh={
            "car": 0.38, "motorcycle": 0.35, "truck": 0.70, "bus": 0.70,
        },
    )
    tracker = VehicleTracker(tracker_cfg, cfg_runtime=cfg["runtime"])
    box = (280.0, 140.0, 360.0, 200.0)

    tracker.step([_detection(box, 2, 0.69)], 1 / 30, 0.0, (360, 640))
    assert tracker._next_id == 1
    tracker.step([_detection(box, 2, 0.70)], 1 / 30, 1 / 30, (360, 640))
    assert tracker._next_id == 2

    tracker.step([_detection((400, 140, 480, 200), 1, 0.30)], 1 / 30, 2 / 30, (360, 640))
    assert tracker._next_id == 2


def test_tracker_class_track_floor_blocks_truck_bus_from_stage_two() -> None:
    cfg = _config()
    tracker_cfg = cfg["tracker"]
    tracker_cfg.update(
        low_thresh=0.22,
        high_thresh=0.35,
        per_class_high_thresh={"car": 0.38, "motorcycle": 0.35, "truck": 0.70, "bus": 0.70},
        per_class_track_floor={"truck": 0.50, "bus": 0.50},
    )
    tracker = VehicleTracker(tracker_cfg, cfg_runtime=cfg["runtime"])
    box = (280.0, 140.0, 360.0, 200.0)
    for frame_idx in range(3):
        tracker.step([_detection(box, 0, 0.90)], 1 / 30, frame_idx / 30, (360, 640))
    original_update_ts = tracker._tracks[1].last_update_ts
    assert tracker._tracks[1].confirmed

    tracker.step([_detection(box, 2, 0.49)], 1 / 30, 3 / 30, (360, 640))

    assert tracker._tracks[1].raw_cls_id == 0
    assert tracker._tracks[1].last_update_ts == original_update_ts


def test_vectorized_tracker_pair_scores_match_scalar_reference_for_both_stages() -> None:
    cfg = _config()
    tracker = VehicleTracker(cfg["tracker"], cfg_runtime=cfg["runtime"])
    initial = [
        _detection((40 + i * 110, 100 + (i % 2) * 15, 112 + i * 110, 190 + (i % 2) * 15), i % 4)
        for i in range(8)
    ]
    tracker.step(initial, 1 / 30, 0.0, (720, 2560))
    tracker.step(
        [_detection((43 + i * 110, 101 + (i % 2) * 15, 115 + i * 110, 191 + (i % 2) * 15), (i + 1) % 4)
         for i in range(8)],
        1 / 30, 1 / 30, (720, 2560),
    )
    track_ids = list(tracker._tracks)
    candidates = [
        _detection((48 + i * 110, 102 + (i % 2) * 15, 120 + i * 110, 192 + (i % 2) * 15), (i * 3) % 4, 0.30)
        for i in range(8)
    ]
    indices = list(range(len(candidates)))
    boxes = [np.asarray(item.box_xyxy, dtype=np.float64) for item in candidates]
    for stage in (1, 2):
        scores, bases = tracker._score_matrices(track_ids, indices, candidates, boxes, 2560, stage)
        expected_scores = np.empty_like(scores)
        expected_bases = np.empty_like(bases)
        for row, track_id in enumerate(track_ids):
            for col, detection in enumerate(candidates):
                expected_scores[row, col], expected_bases[row, col] = tracker._score_pair(
                    tracker._tracks[track_id], detection, boxes[col], 2560, stage
                )
        assert np.max(np.abs(scores - expected_scores)) < 1e-9
        assert np.max(np.abs(bases - expected_bases)) < 1e-9


def test_tracker_step_handles_80_tracks_by_40_detections_under_15ms() -> None:
    cfg = _config()
    cfg["tracker"].update(min_hits=1, min_area_ratio=0.0001, max_lost_sec=10.0)
    tracker = VehicleTracker(cfg["tracker"], cfg_runtime=cfg["runtime"])
    detections = []
    for index in range(80):
        row, col = divmod(index, 10)
        x, y = 20 + col * 130, 20 + row * 95
        detections.append(_detection((x, y, x + 90, y + 65), index % 4, 0.9))
    tracker.step(detections, 1 / 30, 0.0, (1080, 1920))
    tracker.step(detections, 1 / 30, 1 / 30, (1080, 1920))
    reduced = detections[:40]
    timings = []
    for frame_idx in range(2, 7):
        import time

        started = time.perf_counter()
        tracker.step(reduced, 1 / 30, frame_idx / 30, (1080, 1920))
        timings.append((time.perf_counter() - started) * 1000.0)
    assert len(tracker._tracks) == 80
    assert float(np.median(timings)) < 15.0


def test_scipy_and_numpy_assignment_backends_have_equal_optimum() -> None:
    costs = np.asarray([[4.0, 1.0, 3.0], [2.0, 0.0, 5.0]], dtype=np.float64)
    scipy_rows, scipy_cols = linear_sum_assignment(costs)
    numpy_rows, numpy_cols = _numpy_linear_sum_assignment(costs)
    assert costs[scipy_rows, scipy_cols].sum() == pytest.approx(costs[numpy_rows, numpy_cols].sum())


def test_tracker_unconfirmed_miss_and_seconds_lifecycle_at_multiple_fps() -> None:
    cfg = _config()
    box = (280.0, 140.0, 360.0, 200.0)
    callbacks: list[int] = []
    tracker = VehicleTracker(
        cfg["tracker"], on_track_removed=callbacks.append, cfg_runtime=cfg["runtime"]
    )
    tracker.step([_detection(box, 2)], 1 / 30, 0.0, (360, 640))
    assert not tracker._tracks[1].confirmed
    assert tracker.step([], 1 / 30, 1 / 30, (360, 640)) == []
    assert 1 not in tracker._tracks and callbacks == [1]

    for fps in (15, 30):
        removed: list[int] = []
        tracker = VehicleTracker(
            cfg["tracker"], on_track_removed=removed.append, cfg_runtime=cfg["runtime"]
        )
        for frame_idx in range(3):
            tracker.step([_detection(box, 2)], 1 / fps, frame_idx / fps, (360, 640))
        hidden_age = removed_age = None
        for frame_idx in range(3, fps + 6):
            visible = tracker.step([], 1 / fps, frame_idx / fps, (360, 640))
            age = (frame_idx - 2) / fps
            if not visible and hidden_age is None:
                hidden_age = age
            if removed:
                removed_age = age
                break
        assert hidden_age is not None and 0.85 < hidden_age <= 0.85 + 1 / fps
        assert removed_age is not None and 1.0 < removed_age <= 1.0 + 1 / fps
        assert removed == [1]


def test_tracker_camera_fixed_skips_cmc_unless_explicit_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _config()
    tracker = VehicleTracker(cfg["tracker"], cfg_runtime=cfg["runtime"])
    box = (280.0, 140.0, 360.0, 200.0)
    tracker.step([_detection(box, 2)], 1 / 30, 0.0, (360, 640))
    calls = {"cmc": 0, "box": 0}
    original_apply = tracker._kalman.apply_cmc
    original_transform = tracker._transform_box

    def apply(*args: object, **kwargs: object):
        calls["cmc"] += 1
        return original_apply(*args, **kwargs)

    def transform(*args: object, **kwargs: object):
        calls["box"] += 1
        return original_transform(*args, **kwargs)

    monkeypatch.setattr(tracker._kalman, "apply_cmc", apply)
    monkeypatch.setattr(tracker, "_transform_box", transform)
    tracker.step(None, 1 / 30, 1 / 30, (360, 640))
    assert calls == {"cmc": 0, "box": 0}
    tracker.step(None, 1 / 30, 2 / 30, (360, 640), cmc_matrix=np.eye(2, 3))
    assert calls == {"cmc": 1, "box": 2}


def test_dispatcher_selects_class_and_mode_specific_plate_tasks() -> None:
    cfg = _config()
    cfg["dispatcher"]["max_plate_batch"] = 4
    dispatcher = BatchDispatcher(cfg, provider="cpu")
    frame_hw = (200, 300)
    tracks = [
        {"track_id": 1, "confirmed": True, "is_fresh": True,
         "vehicle_box_xyxy": (40.0, 60.0, 100.0, 150.0), "vehicle_class": "motorcycle"},
        {"track_id": 2, "confirmed": True, "is_fresh": True,
         "vehicle_box_xyxy": (120.0, 50.0, 200.0, 160.0), "vehicle_class": "car"},
    ]
    kwargs = dict(
        tracks=tracks, locked_tracks=set(),
        in_flight_track_ids=set(), now_ts=1.0,
        frame_hw=frame_hw, capture_polygon=cfg["camera"]["capture_polygon"],
    )
    front = dispatcher.select_jobs(**kwargs, view_mode="front")
    by_id = {item.track_id: item.tasks for item in front}
    assert by_id == {2: frozenset({"plate"})}
    rear = dispatcher.select_jobs(**kwargs, view_mode="rear")
    rear_by_id = {item.track_id: item.tasks for item in rear}
    assert "plate" in rear_by_id[1]  # Motorcycle plates are expected from the rear.
    assert "plate" in rear_by_id[2]
