"""R2 coverage for the v5 traffic/security pipelines, rendering, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from edge_alpr.config import load_config
from edge_alpr.detect.plate import PLATE_LAYOUTS
from edge_alpr.pipeline import AsyncReaderWorker, SecurityFacePipeline, TrafficPipeline
from edge_alpr.plate.ocr import OcrDecodeResult
from edge_alpr.types import Detection, FrameResult, RoiJob
from edge_alpr.visualize import draw_frame_annotations


ROOT = Path(__file__).resolve().parents[1]


def _config(mode: str = "traffic", view_mode: str = "front") -> tuple[dict, dict]:
    loaded = load_config(
        config_path=ROOT / "configs" / "config.yaml",
        rules_path=ROOT / "configs" / "plate_rules.yaml",
    )
    import copy
    cfg = copy.deepcopy(loaded.inference)
    cfg["app"]["mode"] = mode
    cfg["camera"]["view_mode"] = view_mode
    return cfg, loaded.plate_rules


def _frame() -> np.ndarray:
    return np.random.default_rng(71).integers(30, 245, (240, 320, 3), dtype=np.uint8)


CAR_BOX = np.asarray([70.0, 70.0, 190.0, 210.0], dtype=np.float32)


class _Vehicle:
    def __init__(self, cls_id: int = 2):
        self.cls_id = cls_id
        self.calls = 0

    def detect(self, _frame):
        self.calls += 1
        return [Detection(CAR_BOX.copy(), 0.95, self.cls_id)]


class _Plate:
    def __init__(self, detections=None):
        self.detections = detections or []
        self.calls: list[int] = []

    def detect_batch(self, rois):
        self.calls.append(len(rois))
        return [list(self.detections) for _ in rois]


class _Recognizer:
    def __init__(self):
        self.calls: list[int] = []

    def recognize_batch(self, crops):
        self.calls.append(len(crops))
        return [OcrDecodeResult("30K12345", "30K12345", 0.96, 0.93, ()) for _ in crops]


class _Faces:
    def __init__(self, detections=None):
        self.detections = list(detections or [])
        self.frame_shapes: list[tuple[int, int]] = []
        self.calls = 0

    def detect_frame(self, frame, *, monitor_polygon=None, ignore_polygons=None):
        self.calls += 1
        self.frame_shapes.append(tuple(frame.shape[:2]))
        if self.detections:
            return [self.detections.pop(0)]
        return []


def _reader_job(track_id: int, tasks: set[str], frame: np.ndarray, ts: float = 0.0) -> RoiJob:
    box = np.asarray([0.0, 0.0, float(frame.shape[1]), float(frame.shape[0])], dtype=np.float32)
    return RoiJob(
        track_id=track_id, ts=ts, s_prio=float(track_id),
        tasks=tasks, roi_bgr=frame.copy(), roi_origin=(0, 0),
        vehicle_box_xyxy=box, vehicle_class="car",
    )


def test_reader_runs_one_full_batch_per_model_for_four_vehicles():
    cfg, rules = _config()
    cfg["plate_rules"] = rules
    plate = _Plate([Detection(np.asarray([20, 45, 72, 66], np.float32), 0.94, 0)])
    recognizer = _Recognizer()
    worker = AsyncReaderWorker(cfg, plate, recognizer, max_plate_batch=8)
    texture = _frame()[:96, :96]
    jobs = [_reader_job(tid, {"plate"}, texture) for tid in range(1, 5)]

    results = worker.infer_jobs(jobs)

    assert plate.calls == [4]
    assert recognizer.calls == [4]
    assert len(results) == 4
    assert all(item.plate is not None for item in results)
    assert all(item.plate.plate_box_rel is not None for item in results)
    assert len(results[0].plate.plate_box_rel) == 4


def test_reader_latest_wins_unions_tasks_and_applies_independent_quotas():
    cfg, _ = _config()
    worker = AsyncReaderWorker(
        cfg, _Plate(), _Recognizer(), max_plate_batch=1
    )
    old = _reader_job(1, {"plate"}, np.zeros((24, 24, 3), np.uint8), ts=1.0)
    new = _reader_job(1, {"plate"}, np.full((24, 24, 3), 9, np.uint8), ts=2.0)
    worker.submit([old])
    worker.submit([new])
    assert worker.pending_jobs[1].tasks == {"plate"}
    assert worker.pending_jobs[1].ts == 2.0
    assert int(worker.pending_jobs[1].roi_bgr[0, 0, 0]) == 9
    worker.submit([new, _reader_job(2, {"plate"}, np.zeros((24, 24, 3), np.uint8)),
                   _reader_job(3, {"plate"}, np.zeros((24, 24, 3), np.uint8))])
    assert set(worker.pending_jobs) == {3}


def test_traffic_front_motorcycle_skips_plate_and_security_models():
    cfg, rules = _config(view_mode="front")
    plate, recognizer = _Plate(), _Recognizer()
    pipeline = TrafficPipeline(
        cfg, rules, vehicle_detector=_Vehicle(cls_id=1),
        plate_detector=plate, plate_recognizer=recognizer,
        enable_worker=False,
    )
    result = pipeline.process_image(_frame())
    assert len(result.tracks) == 1
    assert result.tracks[0].vehicle_class == "motorcycle"
    assert result.tracks[0].plate_expected is False
    assert result.mode == "traffic" and result.security_faces == []
    assert plate.calls == [] and recognizer.calls == []
    assert not hasattr(result.tracks[0], "faces")
    pipeline.shutdown()


def test_traffic_never_loads_security_models(monkeypatch):
    import edge_alpr.pipeline as pipeline_module

    cfg, rules = _config()
    def forbidden(*_args, **_kwargs):
        raise AssertionError("traffic mode must not construct M4")
    monkeypatch.setattr(pipeline_module, "FaceDetector", forbidden)
    pipeline = TrafficPipeline(
        cfg, rules, vehicle_detector=_Vehicle(), plate_detector=_Plate(),
        plate_recognizer=_Recognizer(), enable_worker=False,
    )
    frame = _frame()
    pipeline.process_frame(frame, 0.0, sync=True)
    pipeline.shutdown()


def test_security_pipeline_uses_full_frame_m4_tracks_ttl_and_privacy_blur(monkeypatch):
    import edge_alpr.pipeline as pipeline_module

    cfg, rules = _config(mode="security")
    cfg["m4"]["face_ttl_sec"] = 0.25
    face_box = np.asarray([100.0, 100.0, 165.0, 165.0], dtype=np.float32)
    detector = _Faces([(face_box, 0.96)])
    def forbidden(*_args, **_kwargs):
        raise AssertionError("security mode must not construct traffic models")
    monkeypatch.setattr(pipeline_module, "VehicleDetector", forbidden)
    monkeypatch.setattr(pipeline_module, "PlateDetector", forbidden)
    monkeypatch.setattr(pipeline_module, "PlateRecognizer", forbidden)
    pipeline = SecurityFacePipeline(cfg, rules, face_detector=detector)

    frame = _frame()
    first = pipeline.process_frame(frame, 0.0)
    held = pipeline.process_frame(frame, 0.10)
    expired = pipeline.process_frame(frame, 0.36)

    assert detector.frame_shapes == [(240, 320)] * 3
    assert first.mode == "security" and first.tracks == []
    assert first.security_faces[0].face_id == held.security_faces[0].face_id
    assert held.security_faces[0].is_estimated
    assert expired.security_faces == []
    cfg["privacy"]["blur_faces"] = True
    first.blur_faces_active = True
    before = cv2.Laplacian(frame[108:157, 108:157], cv2.CV_64F).var()
    rendered = draw_frame_annotations(frame, first, cfg)
    after = cv2.Laplacian(rendered[108:157, 108:157], cv2.CV_64F).var()
    assert after < before * 0.5
    pipeline.shutdown()


def test_draw_traffic_motorcycle_label_and_plate_blur_do_not_mutate_source():
    cfg, _rules = _config()
    source = _frame()
    from edge_alpr.types import TrackResult
    track = TrackResult(
        track_id=1, in_zone=True, vehicle_box_xyxy=CAR_BOX,
        is_coasting=False, time_since_update_sec=0.0,
        vehicle_class="motorcycle", class_conf=0.9, plate_expected=False,
        plate_text=None, plate_display=None, is_locked=False,
        votes=0, vote_score=0.0, plate_layout=None,
        plate_box_xyxy=np.asarray([100.0, 130.0, 150.0, 150.0], np.float32),
        plate_box_is_estimated=False,
    )
    result = FrameResult(1, 0.0, [track], {}, mode="traffic")
    cfg["privacy"]["blur_plates"] = True
    rendered = draw_frame_annotations(source, result, cfg)
    assert rendered.shape == source.shape
    assert np.array_equal(source, _frame())
    assert result.mode == "traffic"


def test_cli_image_modes_and_security_video_emit_json_and_media(tmp_path, monkeypatch):
    from edge_alpr.types import SecurityFaceBox, TrackResult
    import edge_alpr.pipeline as pipeline_module
    from edge_alpr.cli import main

    class _StubPipeline:
        def __init__(self, mode):
            self.mode = mode
            self.closed = False
        def process_image(self, _frame):
            return FrameResult(
                1, 0.0, [], {}, mode=self.mode,
                security_faces=[SecurityFaceBox(1, np.array([10, 10, 30, 30], np.float32), .9)] if self.mode == "security" else [],
            )
        def process_frame(self, _frame, ts):
            return FrameResult(
                1, float(ts), [], {}, mode=self.mode,
                security_faces=[SecurityFaceBox(2, np.array([12, 12, 32, 32], np.float32), .9)] if self.mode == "security" else [],
            )
        def shutdown(self):
            self.closed = True

    created = []
    def factory(cfg, _rules, **_kwargs):
        obj = _StubPipeline(cfg["app"]["mode"])
        created.append(obj)
        return obj
    monkeypatch.setattr(pipeline_module, "create_pipeline", factory)

    image_path = tmp_path / "input.png"
    assert cv2.imwrite(str(image_path), _frame())
    for mode in ("traffic", "security"):
        media = tmp_path / f"{mode}.png"
        jsonl = tmp_path / f"{mode}.jsonl"
        code = main([
            "--source", str(image_path), "--mode", mode,
            "--config", str(ROOT / "configs" / "config.yaml"),
            "--rules", str(ROOT / "configs" / "plate_rules.yaml"),
            "--output", str(media), "--json-out", str(jsonl), "--no-show",
        ])
        assert code == 0 and cv2.imread(str(media)) is not None
        rows = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 1 and rows[0]["mode"] == mode
        assert "tracks" in rows[0] and "security_faces" in rows[0]
        assert created[-1].closed

    class _Capture:
        def __init__(self, _source):
            self.idx = 0
        def isOpened(self):
            return True
        def get(self, prop):
            if prop == cv2.CAP_PROP_FPS:
                return 30.0
            if prop == cv2.CAP_PROP_POS_MSEC:
                return self.idx * 1000.0 / 30.0
            return 0.0
        def read(self):
            if self.idx >= 2:
                return False, None
            self.idx += 1
            return True, _frame()
        def release(self):
            pass

    class _Writer:
        def __init__(self, *_args):
            self.frames = 0
        def isOpened(self):
            return True
        def write(self, _frame):
            self.frames += 1
        def release(self):
            pass

    writers = []
    monkeypatch.setattr(cv2, "VideoCapture", _Capture)
    monkeypatch.setattr(cv2, "VideoWriter", lambda *args: writers.append(_Writer(*args)) or writers[-1])
    video_json = tmp_path / "security-video.jsonl"
    code = main([
        "--source", str(tmp_path / "synthetic.mp4"), "--mode", "security",
        "--config", str(ROOT / "configs" / "config.yaml"),
        "--rules", str(ROOT / "configs" / "plate_rules.yaml"),
        "--output", str(tmp_path / "security.mp4"), "--json-out", str(video_json),
        "--max-frames", "2", "--no-show",
    ])
    rows = [json.loads(line) for line in video_json.read_text(encoding="utf-8").splitlines()]
    assert code == 0 and len(rows) == 2 and all(row["mode"] == "security" for row in rows)
    assert writers and writers[0].frames == 2
