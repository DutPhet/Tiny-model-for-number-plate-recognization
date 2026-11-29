"""E2E tests for display, CLI exits, output files and synthetic inference engines."""

from __future__ import annotations

import json
import threading
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import pytest

import edge_alpr
from edge_alpr import (
    AlprConfig,
    ConfigError,
    ContractMismatchError,
    Detection,
    FrameAlprResult,
    LetterboxInfo,
    ModelMeta,
    PlateLockEvent,
    PlateObservation,
    RoiJob,
    TrackedPlateResult,
    load_config,
)
from edge_alpr import cli
from edge_alpr import visualize
from edge_alpr.eval.metrics import compute_e2e_metrics
from edge_alpr.runtime import capture as capture_module
from edge_alpr.runtime.capture import CapturedFrame, SourceError
from edge_alpr.runtime import pipeline as runtime_pipeline
from edge_alpr.runtime.pipeline import AlprPipeline as _RealPipeline
from edge_alpr.types import EXIT_BAD_ARGS, EXIT_CONFIG_OR_CONTRACT_ERROR, EXIT_RUNTIME_INFERENCE_ERROR, EXIT_SOURCE_ERROR


def _vehicle(
    track_id: int = 1,
    *,
    plate_text: str | None = None,
    is_locked: bool = False,
    plate_box=(30.0, 50.0, 90.0, 70.0),
    plate_conf: float | None = 0.9,
    estimated: bool = False,
    time_since: float = 0.0,
    usage: str | None = None,
    box=(10.0, 20.0, 200.0, 240.0),
) -> TrackedPlateResult:
    return TrackedPlateResult(
        track_id=track_id,
        vehicle_box_xyxy=box,
        vehicle_y2_raw=float(box[3]),
        touched_bottom=False,
        is_coasting=time_since > 0,
        time_since_update_sec=time_since,
        vehicle_class="car",
        class_conf=0.95,
        class_raw="car",
        plate_text=plate_text,
        plate_display=None,
        is_locked=is_locked,
        votes=3 if is_locked else 1,
        lock_evidence={"votes": 3} if is_locked else None,
        plate_layout="plate_1line" if plate_box is not None else None,
        unsupported_format=False,
        plate_box_xyxy=plate_box,
        plate_box_is_estimated=estimated,
        plate_det_conf=plate_conf,
        ocr_conf_mean=0.95 if plate_text else None,
        ocr_conf_min=0.88 if plate_text else None,
        sharpness=72.0 if plate_text else None,
        plate_color="white",
        usage_category=usage,
    )


def _frame(vehicles=(), *, ts=0.0, frame_idx=0, dropped=0, events=(), single_shot=False):
    return FrameAlprResult(
        frame_idx=frame_idx,
        timestamp_sec=ts,
        vehicles=list(vehicles),
        events=list(events),
        dropped_frames=dropped,
        single_shot=single_shot,
    )


def _display_cfg(**overrides):
    cfg = {
        "display_min_plate_conf": 0.50,
        "display_min_plate_hits": 2,
        "display_min_plate_hits_single_shot": 1,
        "display_hold_sec": 1.0,
        "max_label_iter": 8,
    }
    cfg.update(overrides)
    return cfg


def test_silent_anchor_gate_hits_single_shot_text_hysteresis_and_lock_lifetime():
    state = visualize.VisualizeState()
    gate = _display_cfg()
    direct = _vehicle(1, plate_text=None, plate_box=(10, 10, 20, 20), plate_conf=0.5)
    state.update_plate_hits(1, True)
    assert not state.should_display(direct, 0.0, gate)
    state.update_plate_hits(1, True)
    assert state.should_display(direct, 0.1, gate)

    single_state = visualize.VisualizeState()
    single = _vehicle(2, plate_text=None, plate_box=(10, 10, 20, 20), plate_conf=0.5)
    single_state.update_plate_hits(2, True)
    assert single_state.should_display(single, 0.0, gate, single_shot=True)

    valid_text = _vehicle(3, plate_text="30K12345", plate_box=None, plate_conf=None)
    assert state.should_display(valid_text, 0.2, gate)
    hidden = _vehicle(3, plate_text=None, plate_box=None, plate_conf=None, time_since=0.2)
    assert state.should_display(hidden, 1.2, gate)
    assert not state.should_display(hidden, 1.201, gate)

    over_coast = _vehicle(4, plate_box=None, plate_conf=None, time_since=0.86)
    assert not state.should_display(over_coast, 0.5, gate, max_coast_sec=0.85)
    locked = _vehicle(5, plate_box=None, plate_conf=None, is_locked=True, time_since=99.0)
    assert state.should_display(locked, 10.0, gate, max_coast_sec=0.85)


def test_render_counts_only_fresh_plate_hits_and_requires_two_video_hits(monkeypatch):
    calls = []
    monkeypatch.setattr(visualize.cv2, "rectangle", lambda *args: calls.append(args) or args[0])
    monkeypatch.setattr(visualize.cv2, "putText", lambda *args: args[0])
    state = visualize.VisualizeState()
    cfg = {"display": _display_cfg(), "tracker": {"max_coast_sec": 0.85}}
    frame = np.zeros((100, 160, 3), dtype=np.uint8)

    direct = _vehicle(10, plate_box=(30, 30, 70, 50), plate_conf=0.9)
    visualize.render_frame(frame.copy(), _frame([direct], ts=0.0), cfg, viz_state=state)
    assert state.get_plate_hits(10) == 1
    assert not any(call[3] == visualize.COLOR_PLATE_ONLY_BGR for call in calls)

    estimated = _vehicle(10, plate_box=(30, 30, 70, 50), plate_conf=0.9, estimated=True)
    visualize.render_frame(frame.copy(), _frame([estimated], ts=0.1), cfg, viz_state=state)
    assert state.get_plate_hits(10) == 1
    assert not any(call[3] == visualize.COLOR_PLATE_ONLY_BGR for call in calls)

    visualize.render_frame(frame.copy(), _frame([direct], ts=0.2), cfg, viz_state=state)
    assert state.get_plate_hits(10) == 2
    assert any(call[3] == visualize.COLOR_PLATE_ONLY_BGR for call in calls)


def test_render_colors_labels_and_plate_box_thickness(monkeypatch):
    rectangles = []
    texts = []
    monkeypatch.setattr(
        visualize.cv2,
        "rectangle",
        lambda image, p1, p2, color, thickness=1: rectangles.append((p1, p2, color, thickness)) or image,
    )
    monkeypatch.setattr(
        visualize.cv2,
        "putText",
        lambda image, text, *args: texts.append(text) or image,
    )
    state = visualize.VisualizeState()
    state.update_plate_hits(3, True)
    state.update_plate_hits(3, True)
    cfg = {"display": _display_cfg(), "tracker": {"max_coast_sec": 0.85}}
    vehicles = [
        _vehicle(1, plate_text="30K12345", is_locked=True, usage="DS", box=(5, 30, 105, 130),
                 plate_box=(20, 80, 50, 95)),
        _vehicle(2, plate_text="30K12345", usage="KD", box=(110, 30, 210, 130),
                 plate_box=(120, 80, 150, 95)),
        _vehicle(3, plate_text=None, box=(220, 30, 320, 130), plate_box=(230, 80, 260, 95)),
        _vehicle(4, plate_text="30K12345", is_locked=True, box=(330, 30, 430, 130),
                 plate_box=(340, 80, 370, 95), estimated=True),
    ]
    visualize.render_frame(
        np.zeros((200, 500, 3), dtype=np.uint8),
        _frame(vehicles, ts=0.0, frame_idx=42, dropped=7),
        cfg,
        viz_state=state,
        tier="B",
        is_live=True,
    )

    by_vehicle_box = {p1: color for p1, p2, color, _ in rectangles if p1 in {(5, 30), (110, 30), (220, 30), (330, 30)}}
    assert by_vehicle_box[(5, 30)] == visualize.COLOR_LOCKED_BGR
    assert by_vehicle_box[(110, 30)] == visualize.COLOR_VOTING_BGR
    assert by_vehicle_box[(220, 30)] == visualize.COLOR_PLATE_ONLY_BGR
    assert by_vehicle_box[(330, 30)] == visualize.COLOR_LOCKED_BGR
    assert ((20, 80), (50, 95), visualize.COLOR_PLATE_BOX_BGR, 2) in rectangles
    assert ((340, 80), (370, 95), visualize.COLOR_PLATE_BOX_BGR, 1) in rectangles
    assert "car 30K-123.45 [OK] DS" in texts
    assert "car 30K-123.45 KD" in texts
    for hud_label in ("FPS: 0.0", "Frame: 42", "Tracks: 4", "Locked: 2", "Dropped: 7", "Tier: B"):
        assert hud_label in texts


def test_debug_draw_all_and_video_without_state_respect_the_gate(monkeypatch):
    rectangles = []
    texts = []
    monkeypatch.setattr(
        visualize.cv2,
        "rectangle",
        lambda image, p1, p2, color, thickness=1: rectangles.append((p1, p2, color, thickness)) or image,
    )
    monkeypatch.setattr(visualize.cv2, "putText", lambda image, text, *args: texts.append(text) or image)
    frame = np.zeros((120, 180, 3), dtype=np.uint8)
    vehicle = _vehicle(77, plate_text=None, plate_box=(40, 50, 80, 65), plate_conf=0.99)
    cfg = {"display": _display_cfg(), "tracker": {}}
    visualize.render_frame(frame.copy(), _frame([vehicle]), cfg)
    assert not any(color == visualize.COLOR_PLATE_ONLY_BGR for _, _, color, _ in rectangles)

    visualize.render_frame(frame.copy(), _frame([vehicle]), cfg, debug_draw_all=True)
    assert any(color == visualize.COLOR_DEBUG_BGR for _, _, color, _ in rectangles)
    assert "#77 car" in texts


def test_blur_plates_blurs_the_plate_region_before_drawing_its_outline():
    rng = np.random.default_rng(7)
    frame = rng.integers(0, 256, size=(180, 240, 3), dtype=np.uint8)
    original_crop = frame[70:100, 80:160].copy()
    vehicle = _vehicle(8, plate_text="30K12345", is_locked=True,
                       box=(10, 20, 220, 160), plate_box=(75, 65, 165, 105))
    rendered = visualize.render_frame(
        frame.copy(), _frame([vehicle]),
        {"display": _display_cfg(), "tracker": {}},
        blur_plates=True,
    )
    assert float(rendered[70:100, 80:160].var()) < float(original_crop.var()) * 0.15


def test_label_collision_uses_at_most_eight_iterations_and_clamps(monkeypatch):
    attempts = []
    monkeypatch.setattr(visualize, "_rects_overlap", lambda candidate, placed: attempts.append(candidate) or True)
    rect = visualize._pick_label_y("car 30K-123.45", 110, 65, 119, [(0, 0, 120, 100)], 100, 120, 8)
    assert len(attempts) == 8
    assert 0 <= rect[0] <= rect[2] <= 120
    assert 0 <= rect[1] <= rect[3] <= 100


def test_fps_ema_handles_zero_timestamp_and_hud_can_hide_file_drop_count(monkeypatch):
    state = visualize.VisualizeState()
    assert state.update_fps_ema(0.0) == 0.0
    assert state.update_fps_ema(1.0) == pytest.approx(1.0)
    assert state.update_fps_ema(1.5) == pytest.approx(1.1)

    texts = []
    monkeypatch.setattr(visualize.cv2, "rectangle", lambda image, *args: image)
    monkeypatch.setattr(visualize.cv2, "putText", lambda image, text, *args: texts.append(text) or image)
    visualize.render_frame(
        np.zeros((100, 160, 3), dtype=np.uint8),
        _frame([], ts=2.0, frame_idx=9, dropped=3),
        {"display": _display_cfg()},
        is_live=False,
    )
    assert "Frame: 9" in texts
    assert "Dropped: 3" not in texts


def test_no_plate_log_strips_vehicle_and_event_text_only():
    data = {
        "vehicles": [{"plate_text": "30K12345", "plate_display": "30K-123.45", "votes": 3}],
        "events": [{"plate_text": "30K12345", "lock_ts": 1.0}],
        "single_shot": False,
    }
    stripped = cli._strip_plate_log(data)
    assert stripped["vehicles"][0] == {"plate_text": None, "plate_display": None, "votes": 3}
    assert stripped["events"][0] == {"plate_text": None, "lock_ts": 1.0}
    assert data["vehicles"][0]["plate_text"] == "30K12345"


def test_public_package_version_and_exports():
    assert edge_alpr.__version__ == "3.0.0"
    expected = {
        "AlprConfig", "ConfigError", "load_config", "ContractMismatchError", "ModelMeta",
        "Detection", "FrameAlprResult", "LetterboxInfo", "PlateLockEvent", "PlateObservation",
        "RoiJob", "TrackedPlateResult", "__version__",
    }
    assert set(edge_alpr.__all__) == expected
    for name in expected:
        assert hasattr(edge_alpr, name)


def _cli_args(config_dir: Path, models_dir: Path, source: str, *extra: str) -> list[str]:
    return [
        "--source", source,
        "--config-dir", str(config_dir),
        "--models-dir", str(models_dir),
        *extra,
    ]


def test_cli_exit_2_for_invalid_arguments(capsys):
    assert cli.main([]) == EXIT_BAD_ARGS
    assert "--source" in capsys.readouterr().err


def test_cli_exit_3_for_config_contract_and_missing_model_directory(tmp_path, repo_root, monkeypatch):
    models = tmp_path / "models"
    models.mkdir()
    assert cli.main(_cli_args(tmp_path / "missing-config", models, "clip.mp4")) == EXIT_CONFIG_OR_CONTRACT_ERROR

    monkeypatch.setattr(cli, "load_config", lambda **kwargs: (_ for _ in ()).throw(ContractMismatchError("bad meta")))
    assert cli.main(_cli_args(repo_root / "configs", models, "clip.mp4")) == EXIT_CONFIG_OR_CONTRACT_ERROR

    monkeypatch.undo()
    assert cli.main(_cli_args(repo_root / "configs", tmp_path / "missing-models", "clip.mp4")) == EXIT_CONFIG_OR_CONTRACT_ERROR


def test_cli_exit_4_for_source_open_and_decode_failures(tmp_path, repo_root, monkeypatch):
    models = tmp_path / "models"
    models.mkdir()

    class CannotOpen:
        def __init__(self, **kwargs):
            raise SourceError("open failed")

    monkeypatch.setattr(capture_module, "FrameCapture", CannotOpen)
    assert cli.main(_cli_args(repo_root / "configs", models, "bad.mp4", "--no-video")) == EXIT_SOURCE_ERROR

    class DecodeErrorCapture:
        dropped_frames = 0
        fps_source = 30.0

        def __init__(self, **kwargs):
            pass

        def is_single_image(self):
            return False

        def is_live(self):
            return False

        def read(self):
            raise SourceError("decode error limit")

        def close(self):
            self.closed = True

    monkeypatch.setattr(capture_module, "FrameCapture", DecodeErrorCapture)
    assert cli.main(_cli_args(repo_root / "configs", models, "broken.mp4", "--no-video")) == EXIT_SOURCE_ERROR


class _OneFrameCapture:
    def __init__(self, *, image=False, frames=1, fps=12.0, source="fake.mp4", **kwargs):
        self._image = image
        self._frames = deque(
            CapturedFrame(i, i / fps, np.zeros((180, 240, 3), dtype=np.uint8)) for i in range(frames)
        )
        self.fps_source = fps
        self.dropped_frames = 0
        self.source = source
        self.closed = False

    def is_single_image(self):
        return self._image

    def is_live(self):
        return False

    def read(self):
        return self._frames.popleft() if self._frames else None

    def close(self):
        self.closed = True


def test_cli_exit_5_after_one_failed_oom_retry_and_cache_release(tmp_path, repo_root, monkeypatch):
    models = tmp_path / "models"
    models.mkdir()
    monkeypatch.setattr(capture_module, "FrameCapture", lambda **kwargs: _OneFrameCapture(**kwargs))
    attempts = []
    releases = []
    collections = []

    class Backend:
        def release_cache(self):
            releases.append(True)

    class FailingPipeline:
        def __init__(self, config):
            self._m1_backend = Backend()
            self._plate_worker = None

        def warmup(self, n):
            pass

        def process_frame(self, *args):
            attempts.append(args)
            raise MemoryError("synthetic oom")

    monkeypatch.setattr(runtime_pipeline, "AlprPipeline", FailingPipeline)
    monkeypatch.setattr(cli.gc, "collect", lambda: collections.append(True))
    assert cli.main(_cli_args(repo_root / "configs", models, "oom.mp4", "--no-video")) == EXIT_RUNTIME_INFERENCE_ERROR
    assert len(attempts) == 2
    assert len(releases) == len(collections) == 1


def test_cli_exit_5_for_non_oom_inference_error(tmp_path, repo_root, monkeypatch):
    models = tmp_path / "models"
    models.mkdir()
    monkeypatch.setattr(capture_module, "FrameCapture", lambda **kwargs: _OneFrameCapture(**kwargs))

    class FailingPipeline:
        def __init__(self, config):
            self._plate_worker = None

        def warmup(self, n):
            pass

        def process_frame(self, *args):
            raise RuntimeError("synthetic inference failure")

    monkeypatch.setattr(runtime_pipeline, "AlprPipeline", FailingPipeline)
    assert cli.main(_cli_args(repo_root / "configs", models, "fail.mp4", "--no-video")) == EXIT_RUNTIME_INFERENCE_ERROR


class _FakeBackend:
    def warmup(self, n):
        self.warmup_count = n

    def run(self, batch):
        return np.zeros((1,), dtype=np.float32)


class _FakeDetector:
    def preprocess(self, frame):
        return np.zeros((1, 3, 384, 640), dtype=np.float32), LetterboxInfo(
            1.0, 0.0, 0.0, frame.shape[:2], (384, 640)
        )

    def decode(self, raw, lb):
        return [Detection((20.0, 20.0, 180.0, 180.0), 190.0, 0.95, 1, False)]


class _FakeTracker:
    def step(self, detections, dt_sec, timestamp_sec, frame_hw):
        return [{
            "track_id": 1,
            "vehicle_box_xyxy": (20.0, 20.0, 180.0, 180.0),
            "vehicle_y2_raw": 190.0,
            "touched_bottom": False,
            "is_coasting": False,
            "is_fresh": True,
            "time_since_update_sec": 0.0,
            "vehicle_class": "car",
            "class_conf": 0.95,
            "class_raw": "car",
        }]


class _FakeM2M3Processor:
    def process_batch(self, jobs):
        return [
            PlateObservation(
                track_id=job.track_id,
                ts=job.ts,
                plate_box_xyxy=(80.0, 130.0, 120.0, 150.0),
                plate_box_rel=(0.375, 0.6470588235, 0.625, 0.7647058824),
                plate_det_conf=0.95,
                plate_layout="plate_1line",
                raw_text="30K12345",
                clean="30K12345",
                ocr_conf_mean=0.96,
                ocr_conf_min=0.9,
                sharpness=80.0,
                plate_color="white",
                rejected_reason=None,
                timing_ms={
                    "queue_wait": 0.2,
                    "m2": 1.0,
                    "unwrap": 0.4,
                    "m3": 1.5,
                    "worker_total": 3.0,
                },
            )
            for job in jobs
        ]


class _FakeAsyncWorker:
    def __init__(self, processor):
        self.processor = processor
        self.pending = deque()
        self.same_track_replacements = 0
        self.queue_evictions = 0
        self.queue_rejections = 0
        self.closed = False

    @property
    def worker_overruns(self):
        return self.queue_evictions + self.queue_rejections

    def drain_observations(self):
        ready = list(self.pending)
        self.pending.clear()
        return ready

    def get_running_ids(self):
        return set()

    def submit(self, job):
        self.pending.extend(self.processor.process_batch([job]))
        return "enqueued"

    def on_track_removed(self, tid):
        pass

    def close(self):
        self.closed = True


class _FakeSyncProcessor:
    def process_batch(self, jobs):
        return _FakeM2M3Processor().process_batch(jobs)


def _configured_real_pipeline(config):
    pipeline = _RealPipeline(config)
    processor = _FakeM2M3Processor()
    pipeline.set_components(
        detector=_FakeDetector(),
        m1_backend=_FakeBackend(),
        tracker=_FakeTracker(),
        plate_worker=_FakeAsyncWorker(processor),
        plate_processor=_FakeSyncProcessor(),
    )
    return pipeline


class _FakeWriter:
    instances = []

    def __init__(self, path, fourcc, fps, size):
        self.path = path
        self.fps = fps
        self.size = size
        self.frames = []
        self.released = False
        self.__class__.instances.append(self)

    def isOpened(self):
        return True

    def write(self, frame):
        self.frames.append(frame.copy())

    def release(self):
        self.released = True


def test_cli_video_e2e_writes_video_jsonl_stripped_logs_and_bench(tmp_path, repo_root, monkeypatch, capsys):
    models = tmp_path / "models"
    models.mkdir()
    frames = [CapturedFrame(i, i / 10.0, np.zeros((200, 200, 3), dtype=np.uint8)) for i in range(3)]
    capture = _OneFrameCapture(frames=0, source="clip.mp4", fps=10.0)
    capture._frames = deque(frames)
    monkeypatch.setattr(capture_module, "FrameCapture", lambda **kwargs: capture)
    monkeypatch.setattr(runtime_pipeline, "AlprPipeline", _configured_real_pipeline)
    _FakeWriter.instances.clear()
    monkeypatch.setattr(cv2, "VideoWriter", _FakeWriter)
    real_render_frame = visualize.render_frame
    render_options = []

    def recording_render(*args, **kwargs):
        render_options.append(kwargs)
        return real_render_frame(*args, **kwargs)

    monkeypatch.setattr(visualize, "render_frame", recording_render)

    json_path = tmp_path / "out" / "frames.jsonl"
    args = _cli_args(
        repo_root / "configs", models, "clip.mp4",
        "--output-dir", str(tmp_path / "out"),
        "--output-json", str(json_path),
        "--no-plate-log",
        "--bench",
        "--blur-plates",
        "--debug-draw-all",
    )
    assert cli.main(args) == 0
    rows = [json.loads(line) for line in json_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3
    assert all(row["single_shot"] is False for row in rows)
    assert all(vehicle["plate_text"] is None and vehicle["plate_display"] is None
               for row in rows for vehicle in row["vehicles"])
    assert len(_FakeWriter.instances) == 1
    writer = _FakeWriter.instances[0]
    assert Path(writer.path) == tmp_path / "out" / "output.mp4"
    assert writer.fps == 10.0 and writer.size == (200, 200)
    assert len(writer.frames) == 3 and writer.released
    assert len(render_options) == 3
    assert all(options["blur_plates"] and options["debug_draw_all"] for options in render_options)
    report = capsys.readouterr().out
    assert "BENCH REPORT" in report
    assert "p50" in report and "p95" in report and "p99" in report
    assert capture.closed


def test_cli_single_image_e2e_uses_sync_fake_m2_m3_and_never_locks(tmp_path, repo_root, monkeypatch):
    models = tmp_path / "models"
    models.mkdir()
    image_capture = _OneFrameCapture(image=True, frames=1, source="still.jpg")
    monkeypatch.setattr(capture_module, "FrameCapture", lambda **kwargs: image_capture)
    monkeypatch.setattr(runtime_pipeline, "AlprPipeline", _configured_real_pipeline)
    json_path = tmp_path / "single.jsonl"
    args = _cli_args(
        repo_root / "configs", models, "still.jpg",
        "--no-video", "--output-json", str(json_path),
    )
    assert cli.main(args) == 0
    result = json.loads(json_path.read_text(encoding="utf-8").strip())
    assert result["single_shot"] is True
    assert result["events"] == []
    assert result["vehicles"]
    assert all(not vehicle["is_locked"] and vehicle["votes"] == 0 for vehicle in result["vehicles"])
    assert any(vehicle["plate_text"] == "30K12345" for vehicle in result["vehicles"])


def test_bench_percentiles_interpolate_and_ignore_missing_worker_samples(capsys):
    assert cli._percentile([0.0, 10.0, 20.0], 50) == pytest.approx(10.0)
    assert cli._percentile([0.0, 10.0, 20.0], 95) == pytest.approx(19.0)
    assert cli._percentile([0.0, 10.0, 20.0], 99) == pytest.approx(19.8)
    cli._print_bench_report(
        [{"m1": 1.0, "worker_total": None}, {"m1": 3.0, "worker_total": 8.0}],
        [10.0, 20.0], 100.0, 2,
    )
    output = capsys.readouterr().out
    m1_line = next(line for line in output.splitlines() if line.strip().startswith("m1"))
    worker_line = next(line for line in output.splitlines() if line.strip().startswith("worker_total"))
    assert "2.00" in m1_line and "2.90" in m1_line and "2.98" in m1_line
    assert worker_line.count("8.00") == 3


def test_e2e_metrics_include_censored_tracks_and_both_lock_accuracy_rates():
    predictions = [
        {
            "timestamp_sec": 0.5,
            "events": [{"track_id": 1, "plate_text": "30K12345", "lock_ts": 0.5}],
            "vehicles": [{"track_id": 1, "is_locked": True, "plate_text": "30K12345",
                          "unsupported_format": True, "rejected_reason": "dup_locked_text"}],
        },
        {
            "timestamp_sec": 1.0,
            "events": [{"track_id": 2, "plate_text": "WRONG123", "lock_ts": 1.0}],
            "vehicles": [],
        },
        {"timestamp_sec": 2.0, "events": [], "vehicles": []},
    ]
    ground_truth = [
        {"track_id": 1, "plate_text": "30K12345", "plate_height_px": 24, "readable": True,
         "timestamp_sec": 0.0},
        {"track_id": 2, "plate_text": "31M12345", "plate_height_px": 40, "readable": True,
         "timestamp_sec": 0.5},
        {"track_id": 3, "plate_text": "29B11234", "plate_height_px": 40, "readable": True,
         "timestamp_sec": 0.0},
        {"track_id": 4, "plate_text": "30A12345", "plate_height_px": 23, "readable": True,
         "timestamp_sec": 0.0},
    ]
    metrics = compute_e2e_metrics(predictions, ground_truth)
    assert metrics["eligible_gt_count"] == 3
    assert metrics["lock_count"] == 2
    assert metrics["lock_rate"] == pytest.approx(1.0 / 3.0)
    assert metrics["locked_plate_accuracy"] == pytest.approx(0.5)
    assert metrics["time_to_lock"]["observed_count"] == 2
    assert metrics["time_to_lock"]["censored_count"] == 1
    assert metrics["time_to_lock"]["median_sec"] == pytest.approx(0.5)
    assert metrics["dup_locked_text_count"] == 1
    assert metrics["unsupported_format_count"] == 1
