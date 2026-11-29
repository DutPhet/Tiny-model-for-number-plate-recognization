"""Runtime tests with synthetic sources, engines and plate observations."""

from __future__ import annotations

import threading
import time
from collections import deque

import cv2
import numpy as np
import pytest

from edge_alpr.config import load_config
from edge_alpr.plate import PlateOcrRecognizer
from edge_alpr.runtime import capture as capture_module
from edge_alpr.runtime.capture import FrameCapture, SourceError
from edge_alpr.runtime.pipeline import AlprPipeline
from edge_alpr.runtime.plate_worker import PlateWorker
from edge_alpr.types import Detection, LetterboxInfo, PlateObservation, RoiJob


def _config(config_dir, *, stride: int = 1, single_k: int = 4):
    return load_config(
        config_dir,
        cli_overrides={
            "m1": {"m1_stride": stride},
            "priority": {"single_image_max_k": single_k},
        },
    )


def _job(track_id: int, priority: float = 0.5) -> RoiJob:
    return RoiJob(
        track_id=track_id,
        ts=track_id / 30.0,
        s_prio=priority,
        roi_bgr=np.zeros((32, 64, 3), dtype=np.uint8),
        roi_origin=(0, 0),
        vehicle_box_xyxy=(10.0, 10.0, 180.0, 180.0),
        vehicle_y2_raw=190.0,
        vehicle_class="car",
    )


def _obs(
    track_id: int,
    ts: float,
    *,
    box=(40.0, 60.0, 100.0, 90.0),
    box_rel=(0.1, 0.2, 0.5, 0.4),
    det_conf=0.9,
    clean="30K12345",
    rejected=None,
    timings=None,
) -> PlateObservation:
    rejected_text = clean if clean is not None else None
    return PlateObservation(
        track_id=track_id,
        ts=ts,
        plate_box_xyxy=box,
        plate_box_rel=box_rel,
        plate_det_conf=det_conf,
        plate_layout="plate_1line",
        raw_text=rejected_text,
        clean=clean,
        ocr_conf_mean=0.95,
        ocr_conf_min=0.88,
        sharpness=72.0,
        plate_color="white",
        rejected_reason=rejected,
        timing_ms=timings or {
            "queue_wait": 0.2,
            "m2": 2.0,
            "unwrap": 0.5,
            "m3": 3.0,
            "worker_total": 6.0,
        },
    )


def _track(track_id: int, *, box=(20.0, 30.0, 180.0, 170.0), y2_raw=190.0,
           fresh=True, since=0.0) -> dict:
    return {
        "track_id": track_id,
        "vehicle_box_xyxy": box,
        "vehicle_y2_raw": y2_raw,
        "touched_bottom": False,
        "is_coasting": not fresh,
        "is_fresh": fresh,
        "time_since_update_sec": since,
        "vehicle_class": "car",
        "class_conf": 0.95,
        "class_raw": "car",
    }


class _FakeCapture:
    def __init__(self, frames=(), fps=30.0):
        self.frames = deque(frames)
        self.fps = fps
        self.released = False

    def isOpened(self):
        return True

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return self.fps
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return 24
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return 32
        return 0

    def read(self):
        if self.frames:
            value = self.frames.popleft()
            if value is None:
                return False, None
            return True, value
        return False, None

    def release(self):
        self.released = True


class _RapidLiveCapture(_FakeCapture):
    def __init__(self, count=6):
        super().__init__()
        self.count = count
        self.blocked = threading.Event()
        self.unblock = threading.Event()
        self.read_count = 0

    def read(self):
        if self.read_count < self.count:
            idx = self.read_count
            self.read_count += 1
            return True, np.full((24, 32, 3), idx, dtype=np.uint8)
        self.blocked.set()
        self.unblock.wait(timeout=3.0)
        return False, None


def test_capture_file_reads_every_frame_with_source_timestamps(monkeypatch):
    frames = [np.full((24, 32, 3), i, dtype=np.uint8) for i in range(3)]
    cap = _FakeCapture(frames, fps=20.0)
    monkeypatch.setattr(capture_module, "_open_source", lambda source: cap)
    reader = FrameCapture("dashcam.mp4")
    try:
        captured = [reader.read(), reader.read(), reader.read()]
        assert [frame.frame_idx for frame in captured] == [0, 1, 2]
        assert [frame.timestamp_sec for frame in captured] == pytest.approx([0.0, 0.05, 0.10])
        assert reader.dropped_frames == 0
        assert reader.read() is None
    finally:
        reader.close()
    assert cap.released


def test_capture_live_uses_one_slot_and_counts_dropped_old_frames(monkeypatch):
    cap = _RapidLiveCapture(count=6)
    monkeypatch.setattr(capture_module, "_open_source", lambda source: cap)
    reader = FrameCapture("0")
    try:
        assert reader._live_q.maxsize == 1
        assert cap.blocked.wait(timeout=2.0)
        latest = reader.read()
        assert latest is not None
        assert latest.frame_idx == 5
        assert reader.dropped_frames == 5
    finally:
        cap.unblock.set()
        reader.close()


def test_capture_raises_after_consecutive_decode_errors(monkeypatch):
    cap = _FakeCapture([None, np.zeros((24, 32, 3), dtype=np.uint8), None, None])
    monkeypatch.setattr(capture_module, "_open_source", lambda source: cap)
    reader = FrameCapture("broken.mp4", max_decode_errors=2)
    try:
        assert reader.read() is None
        assert reader.read().frame_idx == 0  # A good frame resets the consecutive-error count.
        assert reader.read() is None
        with pytest.raises(SourceError, match="max_decode_errors = 2"):
            reader.read()
    finally:
        reader.close()


def _bare_worker(depth: int) -> PlateWorker:
    worker = PlateWorker.__new__(PlateWorker)
    worker.max_queue_depth = depth
    worker.cfg = {}
    worker._processor = None
    worker.same_track_replacements = 0
    worker.queue_evictions = 0
    worker.queue_rejections = 0
    worker._lock = threading.Lock()
    worker._queue = deque()
    worker._has_work = threading.Condition(worker._lock)
    return worker


def test_plate_worker_queue_replaces_appends_evicts_and_rejects_by_priority():
    worker = _bare_worker(2)
    assert worker.submit(_job(1, 0.2)) == "enqueued"
    assert worker.submit(_job(2, 0.6)) == "enqueued"
    replacement = _job(1, 0.8)
    assert worker.submit(replacement) == "replaced"
    assert [entry.job.track_id for entry in worker._queue] == [1, 2]
    assert worker._queue[0].job is replacement
    assert worker.same_track_replacements == 1

    assert worker.submit(_job(3, 0.7)) == "evicted"
    assert [entry.job.track_id for entry in worker._queue] == [1, 3]
    assert worker.queue_evictions == 1
    assert worker.submit(_job(4, 0.1)) == "rejected"
    assert worker.queue_rejections == 1
    assert worker.worker_overruns == 2


def test_plate_worker_keeps_per_roi_timings_and_adds_queue_wait():
    started = threading.Event()
    release = threading.Event()

    class Processor:
        def process_batch(self, jobs):
            started.set()
            release.wait(timeout=2.0)
            out = []
            for job in jobs:
                offset = float(job.track_id)
                out.append(_obs(
                    job.track_id,
                    job.ts,
                    timings={
                        "queue_wait": -1.0,
                        "m2": offset,
                        "unwrap": offset + 0.1,
                        "m3": offset + 1.0,
                        "worker_total": 3.0 * offset + 1.1,
                    },
                ))
            return out

    worker = PlateWorker(max_queue_depth=3, cfg={}, processor=Processor())
    observations = []
    try:
        worker.submit(_job(1))
        worker.submit(_job(2))
        assert started.wait(timeout=1.0)
        release.set()
        deadline = time.monotonic() + 2.0
        while len(observations) < 2 and time.monotonic() < deadline:
            observations.extend(worker.drain_observations())
            time.sleep(0.005)
        observations.extend(worker.drain_observations())
    finally:
        release.set()
        worker.close()
    assert {obs.track_id for obs in observations} == {1, 2}
    by_tid = {obs.track_id: obs for obs in observations}
    assert by_tid[1].timing_ms["m2"] == 1.0
    assert by_tid[2].timing_ms["m2"] == 2.0
    assert by_tid[1].timing_ms["unwrap"] == pytest.approx(1.1)
    assert by_tid[2].timing_ms["m3"] == 3.0
    for obs in observations:
        assert obs.timing_ms["queue_wait"] >= 0.0
        assert obs.timing_ms["worker_total"] >= (
            obs.timing_ms["m2"] + obs.timing_ms["unwrap"] + obs.timing_ms["m3"]
        )


class _FakeBackend:
    def __init__(self):
        self.run_count = 0

    def run(self, batch):
        self.run_count += 1
        return np.zeros((1,), dtype=np.float32)

    def warmup(self, n):
        pass


class _FakeDetector:
    def __init__(self, detections):
        self.detections = detections
        self.preprocess_count = 0

    def preprocess(self, frame):
        self.preprocess_count += 1
        return np.zeros((1, 3, 384, 640), dtype=np.float32), LetterboxInfo(
            scale=1.0, pad_x=0.0, pad_y=0.0, src_hw=frame.shape[:2], dst_hw=(384, 640)
        )

    def decode(self, raw, lb):
        return list(self.detections)


class _FakeTracker:
    def __init__(self, active=None):
        self.active = active or [_track(1)]
        self.calls = []

    def step(self, detections, dt_sec, timestamp_sec, frame_hw):
        self.calls.append((detections, dt_sec, timestamp_sec, frame_hw))
        tracks = []
        for source in self.active:
            item = dict(source)
            if detections is None:
                item.update(is_coasting=True, is_fresh=False, time_since_update_sec=max(dt_sec, 0.01))
            tracks.append(item)
        return tracks


class _FakeWorker:
    def __init__(self, observation_batches=(), running_ids=()):
        self.batches = deque(observation_batches)
        self.running_ids = set(running_ids)
        self.submitted = []
        self.same_track_replacements = 0
        self.queue_evictions = 0
        self.queue_rejections = 0
        self.worker_overruns = 0

    def drain_observations(self):
        return list(self.batches.popleft()) if self.batches else []

    def get_running_ids(self):
        return set(self.running_ids)

    def submit(self, job):
        self.submitted.append(job)
        return "enqueued"

    def on_track_removed(self, track_id):
        pass


def test_pipeline_m1_stride_runs_prediction_only_and_keeps_coast_track(config_dir):
    config = _config(config_dir, stride=2)
    pipeline = AlprPipeline(config)
    det = Detection((20.0, 20.0, 180.0, 180.0), 180.0, 0.9, 1, False)
    detector = _FakeDetector([det])
    backend = _FakeBackend()
    tracker = _FakeTracker()
    pipeline.set_components(detector=detector, m1_backend=backend, tracker=tracker)
    frame = np.zeros((200, 200, 3), dtype=np.uint8)

    first = pipeline.process_frame(frame, 0, 0.0)
    skipped = pipeline.process_frame(frame, 1, 1.0 / 30.0)
    third = pipeline.process_frame(frame, 2, 2.0 / 30.0)

    assert backend.run_count == 2
    assert detector.preprocess_count == 2
    assert tracker.calls[0][0] == [det]
    assert tracker.calls[1][0] is None
    assert tracker.calls[2][0] == [det]
    assert len(first.vehicles) == len(skipped.vehicles) == len(third.vehicles) == 1
    assert skipped.vehicles[0].is_coasting


def test_pipeline_dedupes_plate_boxes_and_reprojects_using_raw_vehicle_bottom(config_dir):
    pipeline = AlprPipeline(_config(config_dir))
    active = [_track(1, box=(10.0, 20.0, 150.0, 160.0), y2_raw=180.0), _track(2)]
    tracker = _FakeTracker(active)
    worker = _FakeWorker(
        [[
            _obs(1, 0.0, det_conf=0.6),  # lower confidence comes first
            _obs(2, 0.0, det_conf=0.9),
        ]],
        running_ids={1, 2},
    )
    pipeline.set_components(tracker=tracker, plate_worker=worker)
    result = pipeline.process_frame(np.zeros((200, 200, 3), dtype=np.uint8), 0, 0.0)

    by_tid = {vehicle.track_id: vehicle for vehicle in result.vehicles}
    assert pipeline._track_plate_states[1].miss_streak == 1
    assert by_tid[1].plate_box_xyxy is None
    assert by_tid[2].plate_box_xyxy == pytest.approx((36.0, 62.0, 100.0, 94.0))
    assert not by_tid[2].plate_box_is_estimated
    assert result.plate_obs_count == 2


def test_pipeline_results_include_voter_counts_lock_evidence_and_ocr_metrics(config_dir):
    pipeline = AlprPipeline(_config(config_dir))
    worker = _FakeWorker([[_obs(7, ts)] for ts in (0.0, 0.11, 0.22)], running_ids={7})
    pipeline.set_components(tracker=_FakeTracker([_track(7)]), plate_worker=worker)
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    results = [pipeline.process_frame(frame, i, ts) for i, ts in enumerate((0.0, 0.11, 0.22))]
    vehicle = results[-1].vehicles[0]
    assert vehicle.is_locked
    assert vehicle.plate_text == "30K12345"
    assert vehicle.votes == 3
    assert vehicle.lock_evidence["votes"] == 3
    assert vehicle.ocr_conf_mean == pytest.approx(0.95)
    assert vehicle.ocr_conf_min == pytest.approx(0.88)
    assert vehicle.sharpness == pytest.approx(72.0)


def test_pipeline_exposes_unsupported_format_and_worker_timing_aggregation(config_dir):
    pipeline = AlprPipeline(_config(config_dir))
    active = [_track(1), _track(2, box=(5.0, 5.0, 70.0, 70.0), y2_raw=70.0)]
    worker = _FakeWorker(
        [
            [],
            [
                _obs(1, 0.1, rejected="unsupported_format", timings={
                    "queue_wait": 0.8, "m2": 4.0, "unwrap": 1.0, "m3": 5.0, "worker_total": 13.0,
                }),
                _obs(2, 0.1, box=(10.0, 10.0, 30.0, 25.0), box_rel=(0.1, 0.1, 0.4, 0.4), timings={
                    "queue_wait": 0.2, "m2": 7.0, "unwrap": 2.0, "m3": 9.0, "worker_total": 22.0,
                }),
            ],
        ],
        running_ids={1, 2},
    )
    pipeline.set_components(tracker=_FakeTracker(active), plate_worker=worker)
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    empty = pipeline.process_frame(frame, 0, 0.0)
    populated = pipeline.process_frame(frame, 1, 0.1)

    assert empty.plate_obs_count == 0
    for key in ("queue_wait", "m2", "unwrap", "m3", "worker_total"):
        assert empty.timing_ms[key] is None
    assert populated.plate_obs_count == 2
    assert populated.timing_ms["queue_wait"] == pytest.approx(0.8)
    assert populated.timing_ms["m2"] == pytest.approx(7.0)
    assert populated.timing_ms["unwrap"] == pytest.approx(2.0)
    assert populated.timing_ms["m3"] == pytest.approx(9.0)
    assert populated.timing_ms["worker_total"] == pytest.approx(22.0)
    by_tid = {vehicle.track_id: vehicle for vehicle in populated.vehicles}
    assert by_tid[1].unsupported_format
    assert by_tid[1].ocr_conf_mean == pytest.approx(0.95)
    assert by_tid[1].ocr_conf_min == pytest.approx(0.88)
    assert by_tid[1].sharpness == pytest.approx(72.0)


def test_run_single_image_is_synchronous_top_k_and_never_locks(config_dir):
    pipeline = AlprPipeline(_config(config_dir, single_k=2))
    detections = [
        Detection((0.0, 40.0, 100.0, 180.0), 180.0, 0.9, 1, False),
        Detection((80.0, 10.0, 190.0, 100.0), 100.0, 0.9, 1, False),
        Detection((50.0, 50.0, 195.0, 195.0), 195.0, 0.9, 1, False),
        Detection((0.0, 0.0, 50.0, 80.0), 80.0, 0.9, 1, False),
    ]
    detector = _FakeDetector(detections)
    backend = _FakeBackend()

    class Processor:
        def __init__(self):
            self.jobs = []

        def process_batch(self, jobs):
            self.jobs = list(jobs)
            return [
                _obs(job.track_id, job.ts, box=(job.vehicle_box_xyxy[0] + 5,
                     job.vehicle_box_xyxy[1] + 5, job.vehicle_box_xyxy[0] + 35,
                     job.vehicle_box_xyxy[1] + 20))
                for job in jobs
            ]

    processor = Processor()
    pipeline.set_components(detector=detector, m1_backend=backend, plate_processor=processor)
    result = pipeline.run_single_image(np.zeros((200, 200, 3), dtype=np.uint8))

    assert result.single_shot
    assert len(processor.jobs) == 2
    assert len(result.vehicles) == 2
    assert result.priority_track_ids == []
    assert all(not vehicle.is_locked and vehicle.votes == 0 for vehicle in result.vehicles)
    assert all(vehicle.plate_text == "30K12345" for vehicle in result.vehicles)
    assert result.events == []


def test_single_image_duplicate_plate_box_keeps_the_higher_confidence(config_dir):
    pipeline = AlprPipeline(_config(config_dir, single_k=2))
    detections = [
        Detection((20.0, 20.0, 170.0, 170.0), 170.0, 0.9, 1, False),
        Detection((20.0, 20.0, 170.0, 170.0), 170.0, 0.9, 1, False),
    ]

    class Processor:
        def process_batch(self, jobs):
            return [
                _obs(job.track_id, job.ts, det_conf=0.6 if job.track_id == 0 else 0.9)
                for job in jobs
            ]

    pipeline.set_components(
        detector=_FakeDetector(detections),
        m1_backend=_FakeBackend(),
        plate_processor=Processor(),
    )
    result = pipeline.run_single_image(np.zeros((200, 200, 3), dtype=np.uint8))
    by_tid = {vehicle.track_id: vehicle for vehicle in result.vehicles}
    assert by_tid[0].plate_box_xyxy is None
    assert by_tid[0].plate_text is None
    assert by_tid[1].plate_text == "30K12345"
    assert not by_tid[1].is_locked


def test_plate_ocr_recognizer_remains_exported_from_package():
    assert PlateOcrRecognizer.__name__ == "PlateOcrRecognizer"
