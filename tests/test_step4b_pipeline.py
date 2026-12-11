"""R2 coverage for the v5 traffic pipelines, rendering, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from edge_alpr.config import load_config
from edge_alpr.detect.plate import PLATE_LAYOUTS
from edge_alpr.pipeline import AsyncReaderWorker, TrafficPipeline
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


def test_reader_rejects_incomplete_two_line_motorcycle_read():
    cfg, rules = _config(view_mode="both")
    cfg["plate_rules"] = rules

    class ShortRead(_Recognizer):
        arch = "ppocr"

        def confirm_short_motorcycle_rows(self, crops, texts):
            assert len(crops) == 1 and texts == ["30K12345"]
            return [False]

    layout_id = PLATE_LAYOUTS.index("plate_2line")
    plate = _Plate([Detection(np.array([25, 35, 70, 65], np.float32), .95, layout_id)])
    worker = AsyncReaderWorker(cfg, plate, ShortRead(), max_plate_batch=1)
    job = _reader_job(1, {"plate"}, _frame()[:96, :96])
    job.vehicle_class = "motorcycle"
    observation = worker.infer_jobs([job])[0].plate
    assert observation.plate_box_rel is not None
    assert observation.rejected_reason == "quality_gate"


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


def test_plate_at_padded_vehicle_edge_roundtrips_to_original_pixels():
    from edge_alpr.backend import from_relative_box
    from edge_alpr.pipeline import extract_vehicle_roi

    cfg, rules = _config()
    cfg["plate_rules"] = rules
    frame = _frame()
    vehicle = np.array([90, 100, 210, 185], np.float32)
    expected = np.array([145, 171, 189, 192], np.float32)
    roi, (x, y) = extract_vehicle_roi(frame, vehicle, cfg["roi"]["pad_ratio"])
    assert y + roi.shape[0] >= expected[3] > vehicle[3]
    local = expected - [x, y, x, y]
    worker = AsyncReaderWorker(cfg, _Plate([Detection(local, .95, 0)]), _Recognizer(), max_plate_batch=1)
    job = RoiJob(track_id=3, ts=.2, s_prio=1, tasks={"plate"}, roi_bgr=roi, roi_origin=(x, y),
                 vehicle_box_xyxy=vehicle, vehicle_y2_raw=190, vehicle_class="car")
    observation = worker.infer_jobs([job])[0].plate
    np.testing.assert_array_equal(observation.plate_box_xyxy, expected)
    ref = vehicle.copy()
    ref[3] = job.vehicle_y2_raw
    np.testing.assert_allclose(from_relative_box(observation.plate_box_rel, ref, frame.shape[:2]), expected)


def test_traffic_front_motorcycle_skips_plate():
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
    assert result.mode == "traffic"
    assert plate.calls == [] and recognizer.calls == []
    pipeline.shutdown()


def test_pending_motorcycle_rereads_new_pixels_without_voting_on_a_miss():
    from edge_alpr.types import PlateObservation, ReadResult

    cfg, rules = _config(view_mode="both")
    cfg["tracker"]["min_hits"] = 1
    pipeline = TrafficPipeline(cfg, rules, vehicle_detector=_Vehicle(cls_id=1),
                               plate_detector=_Plate(), plate_recognizer=_Recognizer(), enable_worker=False)
    crops = []
    def infer(jobs):
        result = []
        for job in jobs:
            crops.append((job.roi_bgr.shape, int(job.roi_bgr[0, 0, 0])))
            observation = PlateObservation(track_id=job.track_id, ts=job.ts, rejected_reason="no_plate")
            if len(crops) == 1:
                observation = PlateObservation(track_id=job.track_id, ts=job.ts,
                    plate_box_xyxy=np.array([123, 148, 141, 160]),
                    plate_box_rel=np.array([.44, .56, .59, .64]), plate_det_conf=.95,
                    raw_text="30K12345", clean_text="30K12345", ocr_conf_mean=.96,
                    ocr_conf_min=.92, sharpness=100, plate_layout="plate_2line")
            result.append(ReadResult(job.track_id, job.ts, {"plate"}, observation))
        return result

    pipeline.worker.infer_jobs = infer
    try:
        for index in range(3):
            frame = np.full((240, 320, 3), index, np.uint8)
            result = pipeline.process_frame(frame, index * .15, sync=True)
            track, = result.tracks
            assert not track.is_locked and track.votes == 1
        assert crops[1][0][0] < crops[0][0][0] and crops[1][0][1] < crops[0][0][1]
        assert crops[2][0] == crops[0][0]
        assert [pixel for _, pixel in crops] == [0, 1, 2]
    finally:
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


def test_cli_image_modes_and_fullframe_video_emit_json_and_media(tmp_path, monkeypatch):
    import edge_alpr.pipeline as pipeline_module
    from edge_alpr.cli import main

    class _StubPipeline:
        def __init__(self, mode):
            self.mode = mode
            self.closed = False
        def process_image(self, _frame):
            return FrameResult(
                1, 0.0, [], {}, mode=self.mode,
            )
        def process_frame(self, _frame, ts):
            return FrameResult(
                1, float(ts), [], {}, mode=self.mode,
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
    for mode in ("traffic", "traffic_fullframe"):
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
        assert "tracks" in rows[0]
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
    video_json = tmp_path / "fullframe-video.jsonl"
    code = main([
        "--source", str(tmp_path / "synthetic.mp4"), "--mode", "traffic_fullframe",
        "--config", str(ROOT / "configs" / "config.yaml"),
        "--rules", str(ROOT / "configs" / "plate_rules.yaml"),
        "--output", str(tmp_path / "fullframe.mp4"), "--json-out", str(video_json),
        "--max-frames", "2", "--no-show",
    ])
    rows = [json.loads(line) for line in video_json.read_text(encoding="utf-8").splitlines()]
    assert code == 0 and len(rows) == 2 and all(row["mode"] == "traffic_fullframe" for row in rows)
    assert writers and writers[0].frames == 2
