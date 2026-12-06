"""Focused v5.1 foundation coverage for zones, plate batching and security faces."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import yaml

from edge_alpr.config import ConfigError, load_config
from edge_alpr.detect.face import FaceDetector
from edge_alpr.detect.vehicle import VehicleDetector
from edge_alpr.tracking.dispatcher import BatchDispatcher
from edge_alpr.tracking.security_face import SecurityFaceTracker
from edge_alpr.types import VEHICLE_CLASSES
from edge_alpr.zones import is_in_security_zone


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "config.yaml"
RULES = ROOT / "configs" / "plate_rules.yaml"


class _StubBackend:
    def __init__(self, output: np.ndarray) -> None:
        self.output = output
        self.inputs: list[np.ndarray] = []

    def run(self, batch: np.ndarray) -> np.ndarray:
        self.inputs.append(batch.copy())
        return self.output


def _cfg() -> dict:
    loaded = load_config(CONFIG, RULES)
    return deepcopy(loaded.inference)


def _track(track_id: int, box: tuple[float, float, float, float], **updates: object) -> dict:
    track: dict[str, object] = {
        "track_id": track_id,
        "confirmed": True,
        "is_fresh": True,
        "is_coasting": False,
        "vehicle_class": "car",
        "vehicle_box_xyxy": np.asarray(box, dtype=np.float32),
        "plate_expected": True,
    }
    track.update(updates)
    return track


def _batch_tracks(count: int = 10) -> list[dict]:
    return [
        _track(
            track_id,
            (80.0 + track_id * 50.0, 200.0 + track_id * 50.0, 120.0 + track_id * 50.0, 350.0 + track_id * 50.0),
        )
        for track_id in range(1, count + 1)
    ]


def test_v5_config_contract_and_empty_security_monitor(tmp_path: Path) -> None:
    cfg = _cfg()
    assert cfg["app"]["mode"] == "traffic"
    assert cfg["m1"]["classes"] == list(VEHICLE_CLASSES)
    assert cfg["security"]["monitor_polygon"] == []
    assert is_in_security_zone(np.asarray([1, 1, 5, 5]), [], [], (20, 20))

    cfg["app"]["mode"] = "invalid"
    bad_config = tmp_path / "config.yaml"
    bad_config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ConfigError, match="app.mode"):
        load_config(bad_config, RULES)


@pytest.mark.parametrize(
    ("view_mode", "expected"),
    [
        ("front", {2: {"plate"}, 3: {"plate"}}),
        ("rear", {1: {"plate"}, 2: {"plate"}, 3: {"plate"}}),
    ],
)
def test_batch_dispatcher_plate_rules(view_mode: str, expected: dict) -> None:
    cfg = _cfg()
    cfg["camera"]["view_mode"] = view_mode
    cfg["dispatcher"]["max_plate_batch"] = 8
    dispatcher = BatchDispatcher(cfg, provider="cpu")
    tracks = [
        _track(1, (100, 400, 150, 500), vehicle_class="motorcycle"),
        _track(2, (200, 400, 250, 500), vehicle_class="car"),
        _track(3, (300, 400, 350, 500), vehicle_class="truck"),
    ]
    polygon = cfg["camera"]["capture_polygon"]
    jobs = dispatcher.select_jobs(
        tracks, set(), set(), 0.0, (1000, 1000), polygon, view_mode
    )
    assert {job.track_id: set(job.tasks) for job in jobs} == expected
    assert dispatcher.is_plate_expected("motorcycle", "front") is False
    assert dispatcher.is_plate_expected("motorcycle", "rear") is True

def test_batch_dispatcher_plate_budget_and_eligibility() -> None:
    cfg = _cfg()
    cfg["dispatcher"]["max_plate_batch"] = 8
    dispatcher = BatchDispatcher(cfg, provider="cpu")
    tracks = _batch_tracks()
    tracks.extend(
        [
            _track(11, (0, 400, 40, 500)),  # Outside capture area.
            _track(12, (100, 400, 150, 500), is_coasting=True, is_fresh=False),
            _track(13, (100, 400, 150, 500), confirmed=False),
        ]
    )
    decisions = dispatcher.select_jobs(
        tracks,
        set(),
        {4},
        1.0,
        (1000, 1000),
        cfg["camera"]["capture_polygon"],
        "rear",
    )
    plate_ids = {item.track_id for item in decisions if "plate" in item.tasks}
    assert plate_ids == {2, 3, 5, 6, 7, 8, 9, 10}
    assert all(4 not in (item.track_id,) for item in decisions)

    locked = dispatcher.select_jobs(
        tracks[:10],
        set(range(1, 11)),
        {10},
        2.0,
        (1000, 1000),
        cfg["camera"]["capture_polygon"],
        "rear",
    )
    assert not any("plate" in item.tasks for item in locked)
    assert not locked


def test_batch_dispatcher_plate_cooldown_attempt_limits_and_cleanup() -> None:
    cfg = _cfg()
    dispatcher = BatchDispatcher(cfg, provider="cpu")
    car = _track(7, (200, 400, 300, 500))
    for _ in range(10):
        dispatcher.record_plate_miss(7, 5.0)
    assert dispatcher.plate_miss_streak[7] == 0
    assert dispatcher.plate_cooldown_until[7] == pytest.approx(6.0)
    kwargs = ([car], set(), set())
    assert not dispatcher.select_jobs(
        *kwargs, 5.99, (1000, 1000), cfg["camera"]["capture_polygon"], "rear"
    )
    assert dispatcher.select_jobs(
        *kwargs, 6.0, (1000, 1000), cfg["camera"]["capture_polygon"], "rear"
    )

def test_vehicle_detector_applies_ignore_zone_and_geometry_guards() -> None:
    cfg = _cfg()
    cfg["camera"]["ignore_polygons"] = [
        [[0.25, 0.40], [0.40, 0.40], [0.40, 0.65], [0.25, 0.65]]
    ]
    output = np.zeros((1, 8, 5040), dtype=np.float32)
    output[0, :4, 0] = [200, 200, 80, 60]
    output[0, 6, 0] = 0.95  # car centered inside ignore polygon
    output[0, :4, 1] = [450, 200, 80, 60]
    output[0, 6, 1] = 0.90  # valid car outside ignore polygon
    backend = _StubBackend(output)
    detector = VehicleDetector(cfg, backend=backend)
    detections = detector.detect(np.zeros((384, 640, 3), dtype=np.uint8))
    assert len(detections) == 1
    assert detections[0].cls_id == 2
    np.testing.assert_allclose(detections[0].box_xyxy, [410, 170, 490, 230])


def test_face_detector_runs_full_frame_contract_and_uses_configured_zones() -> None:
    cfg = _cfg()
    cfg["security"]["monitor_polygon"] = [
        [0.40, 0.40], [0.60, 0.40], [0.60, 0.60], [0.40, 0.60]
    ]
    output = np.zeros((1, 5, 5040), dtype=np.float32)
    output[0, :4, 0] = [320, 192, 40, 44]
    output[0, 4, 0] = 0.95
    backend = _StubBackend(output)
    detector = FaceDetector(cfg, backend=backend)
    frame = np.zeros((384, 640, 3), dtype=np.uint8)
    faces = detector.detect_frame(frame)
    assert len(faces) == 1
    assert backend.inputs[0].shape == (1, 3, 384, 640)
    assert backend.inputs[0].dtype == np.float32

    cfg["camera"]["ignore_polygons"] = [cfg["security"]["monitor_polygon"]]
    assert detector.detect_frame(frame) == []


def test_security_face_tracker_iou_ema_and_plate_dispatch() -> None:
    tracker = SecurityFaceTracker(
        {"iou_match_thresh": 0.30, "ema_alpha": 0.60, "face_ttl_sec": 0.25}
    )
    first = tracker.update([(np.asarray([10, 10, 30, 30]), 0.9)], 0.0, (100, 100))
    moved = tracker.update([(np.asarray([12, 10, 32, 30]), 0.8)], 0.1, (100, 100))
    assert first[0].face_id == moved[0].face_id == 1
    np.testing.assert_allclose(moved[0].face_box_xyxy, [11.2, 10, 31.2, 30], atol=1e-5)
    estimated = tracker.update([], 0.2, (100, 100))
    assert estimated[0].is_estimated is True
    assert tracker.update([], 0.36, (100, 100)) == []

    dispatcher = BatchDispatcher(_cfg(), provider="cpu")
    settled_jobs = dispatcher.select_jobs(
        [_track(4, (200, 400, 300, 500))],
        set(),
        set(),
        1.0,
        (1000, 1000),
        _cfg()["camera"]["capture_polygon"],
        "rear",
    )
    assert settled_jobs and settled_jobs[0].tasks == frozenset({"plate"})
