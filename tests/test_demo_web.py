from __future__ import annotations

import base64
import json
from pathlib import Path
import subprocess
import sys
import threading
import time

import cv2
import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient

from demo.engine import DemoEngine
from demo.registry import ARCHITECTURES
from demo.server import MediaStreamController, create_app


def _asyncio_loop_available() -> bool:
    try:
        result = subprocess.run(
            [sys.executable, "-c", "import asyncio; asyncio.run(asyncio.sleep(0))"],
            capture_output=True, timeout=2, check=False,
        )
    except subprocess.TimeoutExpired:
        return False
    return result.returncode == 0


_TESTCLIENT_AVAILABLE = _asyncio_loop_available()


def _write_weights(directory: Path, modules: set[str] | None = None) -> dict[str, Path]:
    selected_modules = modules or {"m1", "m2", "m3"}
    paths: dict[str, Path] = {}
    for module in selected_modules:
        for model in ARCHITECTURES[module]:
            path = directory / model.filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"stub graph")
            meta: dict[str, object] = {
                "module": model.runtime_module,
                "arch": model.arch,
                "input_hw": list(model.input_hw),
                "output_layout": "ctc_probs_NTC" if module == "m3" else "stub",
            }
            if module == "m1":
                meta["class_names"] = ["car", "motorcycle", "truck", "bus"]
            elif module == "m2":
                meta["class_names"] = ["plate_1line", "plate_2line"]
            elif module == "m3":
                meta["charset"] = "0123456789ABCDEFGHKLMNPRSTUVXYZ"
            path.with_suffix(".meta.json").write_text(json.dumps(meta), encoding="utf-8")
            paths[f"{module}:{model.arch}"] = path
    return paths


def _traffic_result():
    from edge_alpr.types import FrameResult, TrackResult

    track = TrackResult(
        track_id=11,
        in_zone=True,
        vehicle_box_xyxy=np.asarray([2, 3, 38, 29], dtype=np.float32),
        is_coasting=False,
        time_since_update_sec=0.0,
        vehicle_class="car",
        class_conf=0.91,
        plate_text="30A12345",
        plate_display="30A-123.45",
        is_locked=True,
        votes=4,
        vote_score=2.7,
        plate_layout="plate_1line",
        plate_box_xyxy=np.asarray([10, 17, 31, 25], dtype=np.float32),
        plate_box_is_estimated=False,
        plate_expected=True,
    )
    return FrameResult(
        frame_idx=3,
        timestamp_sec=0.2,
        tracks=[track],
        timing_ms={"m1": 1.0, "tracker": 0.2, "total": 1.8},
        mode="traffic",
        fps=24.0,
    )


def _pipeline_factory(cfg, rules, **kwargs):

    class StubPipeline:
        def __init__(self):
            self.cfg = cfg
            self.closed = False

        def process_image(self, frame):
            return self.result(frame, 0.0)

        def process_frame(self, frame, timestamp_sec=None, *, sync=False):
            return self.result(frame, timestamp_sec or 0.0)

        def result(self, frame, timestamp):
            return _traffic_result()

        def shutdown(self):
            self.closed = True

    return StubPipeline()


def _make_app(
    tmp_path: Path,
    *,
    weights_name: str = "weights",
    capture_factory=None,
):
    weights = tmp_path / weights_name
    weights.mkdir(parents=True, exist_ok=True)
    (tmp_path / "samples").mkdir(parents=True, exist_ok=True)
    app = create_app(
        weights_dir=weights,
        captures_dir=tmp_path / "captures",
        samples_dir=tmp_path / "samples",
        base_config_path=Path("configs/config.yaml").resolve(),
        plate_rules_path=Path("configs/plate_rules.yaml").resolve(),
        engine=DemoEngine(),
        pipeline_factory=_pipeline_factory,
        capture_factory=capture_factory,
    )
    return app, weights


def _load_app_for_runtime_tests(app, weights):
    from demo.registry import selection_from_preset

    selection = selection_from_preset(
        "yolo_ppocr",
        weights_dir=weights,
        base_config_path=Path("configs/config.yaml").resolve(),
        plate_rules_path=Path("configs/plate_rules.yaml").resolve(),
    )
    info = app.state.engine.load(selection, pipeline_factory=_pipeline_factory)
    app.state.pipeline_generation += 1
    app.state.pipeline_stream_generation = app.state.stream.state()["generation"]
    app.state.pipeline_dirty = False
    app.state.session_info = info
    app.state.active_preset_id = "yolo_ppocr"
    app.state.render_context = (app.state.engine.selection, app.state.engine.runtime_config)


def _first_mjpeg_chunk(app) -> bytes:
    generation = app.state.stream.state()["generation"]
    return app.state.make_next_mjpeg_chunk(generation)()


def _call_async_endpoint_without_await(endpoint):
    coroutine = endpoint()
    try:
        coroutine.send(None)
    except StopIteration as completed:
        return completed.value
    raise AssertionError("Endpoint unexpectedly awaited an asynchronous operation")


def test_api_state_keeps_active_preset_and_resolved_model_paths(tmp_path):
    app, weights = _make_app(tmp_path)
    _write_weights(weights, {"m1", "m2", "m3"})
    _load_app_for_runtime_tests(app, weights)
    endpoint = next(route.endpoint for route in app.routes if getattr(route, "path", None) == "/api/state")
    try:
        state = _call_async_endpoint_without_await(endpoint)
        assert state["config"]["preset_id"] == "yolo_ppocr"
        for module, path in app.state.session_info["models"].items():
            assert state["config"][f"{module}_model_path"] == path
    finally:
        app.state.stream.close()
        app.state.engine.close()


@pytest.mark.skipif(not _TESTCLIENT_AVAILABLE, reason="TestClient cần socketpair/asyncio loop; backend không khả dụng trong môi trường hiện tại")
def test_fastapi_api_end_to_end(tmp_path):
    class FakeCapture:
        def __init__(self, source):
            self.source = source
            self.index = 0
            self.released = False

        def isOpened(self):
            return True

        def read(self):
            if self.index >= 5:
                return False, None
            self.index += 1
            return True, np.full((8, 10, 3), self.index, dtype=np.uint8)

        def get(self, prop):
            return 25.0

        def set(self, prop, value):
            self.index = int(value)
            return True

        def release(self):
            self.released = True

    captures = []

    def capture_factory(source):
        capture = FakeCapture(source)
        captures.append(capture)
        return capture

    app, weights = _make_app(tmp_path, capture_factory=capture_factory)
    with TestClient(app) as client:
        home = client.get("/")
        assert home.status_code == 200
        assert "VN-EdgeAlpr Monitor" in home.text and 'id="boxes"' in home.text
        assert client.get("/static/styles.css").status_code == 200

        state = client.get("/api/state").json()
        assert len(state["presets"]) == 4
        assert {preset["preset_id"] for preset in state["presets"]} >= {
            "yolo_ppocr", "dfine_ppocr", "yolo_lprnet", "dfine_lprnet"
        }
        assert client.post("/api/session/pretrained").status_code == 404

        missing = client.post("/api/session/load", json={"preset_id": "yolo_ppocr"})
        assert missing.status_code == 400
        assert "Thiếu trọng số ONNX" in missing.json()["detail"]

        _write_weights(weights, {"m1", "m2", "m3"})
        state = client.get("/api/state").json()
        assert {module: len(state["weights"][module]) for module in ("m1", "m2", "m3")} == {
            "m1": 2, "m2": 1, "m3": 2
        }
        assert all(item["status"] == "ready" for module in state["weights"].values() for item in module)

        loaded = client.post("/api/session/load", json={"preset_id": "yolo_ppocr"})
        assert loaded.status_code == 200
        assert loaded.json()["ok"] is True
        state = client.get("/api/state").json()
        assert state["session"]["loaded"] is True
        assert "pretrained" not in state["session"] and "banner" not in state["session"]
        assert state["config"]["preset_id"] == "yolo_ppocr"
        for module, model_path in loaded.json()["session"]["models"].items():
            assert state["config"][f"{module}_model_path"] == model_path

        custom_loaded = client.post("/api/session/load", json={})
        assert custom_loaded.status_code == 200
        custom_state = client.get("/api/state").json()
        assert custom_state["config"]["preset_id"] is None
        for module, model_path in custom_loaded.json()["session"]["models"].items():
            assert custom_state["config"][f"{module}_model_path"] == model_path

        assert client.post("/api/session/load", json={"preset_id": "yolo_ppocr"}).status_code == 200
        pixels = np.full((32, 40, 3), (30, 100, 190), dtype=np.uint8)
        ok, encoded = cv2.imencode(".png", pixels)
        assert ok
        result = client.post(
            "/api/infer/image",
            files={"file": ("sample.png", encoded.tobytes(), "image/png")},
        )
        assert result.status_code == 200
        data = result.json()
        assert base64.b64decode(data["annotated_image_base64"])
        vehicle = data["vehicles"][0]
        assert (vehicle["vehicle_class"], vehicle["class_conf"]) == ("car", 0.91)
        assert vehicle["plate_display"] == "30A-123.45"
        assert vehicle["votes"] == 4 and vehicle["vote_score"] == 2.7
        assert base64.b64decode(vehicle["vehicle_crop_base64"])
        assert base64.b64decode(vehicle["plate_crop_base64"])
        assert data["summary_counts"]["total_vehicles"] == 1
        assert "render" in data["timing_ms"] and data["timing_ms"]["render"] >= 0.0

        privacy = client.post("/api/session/privacy", json={"blur_plates": True})
        assert privacy.status_code == 200
        assert privacy.json()["blur_plates"] is True
        jsonl = client.get("/api/export/jsonl")
        assert jsonl.status_code == 200 and '"plate_display": "30A-123.45"' in jsonl.text
        csv_result = client.get("/api/export/csv")
        assert csv_result.status_code == 200 and "30A-123.45" in csv_result.text


        sample = tmp_path / "samples" / "sample.mp4"
        sample.write_bytes(b"video stub")
        opened = client.post("/api/stream/video", json={"path": str(sample), "loop": True})
        assert opened.status_code == 200 and opened.json()["active"] is True
        assert client.post("/api/stream/control", json={"action": "pause"}).json()["playing"] is False
        assert client.post("/api/stream/control", json={"action": "step"}).json()["active"] is True
        assert client.post("/api/stream/control", json={"action": "restart"}).json()["running"] is True
        assert client.post("/api/stream/control", json={"action": "loop", "loop": False}).json()["loop"] is False
        assert client.post("/api/stream/control", json={"action": "stop"}).json()["active"] is False
        assert captures[-1].released is True

        camera = client.post("/api/stream/camera", json={"source": "0"})
        assert camera.status_code == 200 and camera.json()["kind"] == "camera"
        assert client.post("/api/stream/control", json={"action": "stop"}).status_code == 200
        assert captures[-1].released is True


def test_media_stream_controls_step_restart_loop_and_release(tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"stub")

    class FakeCapture:
        def __init__(self, source):
            self.index = 0
            self.released = False

        def isOpened(self):
            return True

        def read(self):
            if self.index >= 3:
                return False, None
            self.index += 1
            return True, np.full((3, 4, 3), self.index, dtype=np.uint8)

        def get(self, prop):
            return 10.0

        def set(self, prop, value):
            self.index = int(value)
            return True

        def release(self):
            self.released = True

    captures = []

    def factory(source):
        capture = FakeCapture(source)
        captures.append(capture)
        return capture

    controller = MediaStreamController(capture_factory=factory)
    assert controller.open_video(video)["running"] is True
    assert controller.read_frame()[1] == 0.0
    controller.control("pause")
    assert controller.read_frame() is None
    controller.control("step")
    assert controller.read_frame() is not None
    assert controller.state()["playing"] is False
    controller.control("restart")
    assert controller.read_frame()[1] == 0.0
    controller.control("loop", loop=True)
    assert controller.state()["loop"] is True
    controller.stop()
    assert captures[0].released is True
    assert controller.state()["active"] is False
    controller.close()


class _FakeClock:
    def __init__(self):
        self.value = 0.0

    def monotonic(self):
        return self.value

    def advance(self, seconds):
        self.value += float(seconds)


class _PacingCapture:
    def __init__(self, _source, *, fps=10.0, frame_count=100):
        self.index = 0
        self.fps = fps
        self.frame_count = frame_count
        self.read_calls = 0
        self.grab_calls = 0
        self.retrieve_calls = 0
        self.last_frame = None
        self.released = False

    def isOpened(self):
        return True

    def get(self, prop):
        return self.fps

    def _next(self):
        if self.index >= self.frame_count:
            return False, None
        value = self.index
        self.index += 1
        self.last_frame = np.full((2, 2, 3), value, dtype=np.uint8)
        return True, self.last_frame

    def read(self):
        self.read_calls += 1
        return self._next()

    def grab(self):
        self.grab_calls += 1
        ok, _ = self._next()
        return ok

    def retrieve(self):
        self.retrieve_calls += 1
        return self.last_frame is not None, self.last_frame

    def set(self, _prop, value):
        self.index = int(value)
        self.last_frame = None
        return True

    def release(self):
        self.released = True


def _open_pacing_controller(tmp_path, *, fps=10.0, frame_count=100, fake_clock=True):
    video = tmp_path / "pacing.mp4"
    video.write_bytes(b"stub")
    clock = _FakeClock()
    captures = []

    def factory(source):
        capture = _PacingCapture(source, fps=fps, frame_count=frame_count)
        captures.append(capture)
        return capture

    controller = MediaStreamController(
        factory, monotonic=clock.monotonic if fake_clock else time.monotonic
    )
    controller.open_video(video)
    if fake_clock:
        controller._wait_locked = lambda timeout: clock.advance(timeout)
    return controller, captures[0], clock


def test_video_realtime_pacing_waits_when_inference_is_faster(tmp_path):
    controller, capture, clock = _open_pacing_controller(tmp_path)
    first = controller.read_frame()
    consumed = controller.wait_for_latest_input(threading.Event())
    second = controller.read_frame()
    controller.mark_inferred()
    clock.advance(0.5)
    controller.mark_inferred()

    assert first is not None and first[1] == 0.0
    assert consumed is not None and consumed[1] == 0.0
    assert second is not None and second[1] == pytest.approx(0.1)
    assert clock.value == pytest.approx(0.6, abs=2e-6)
    assert capture.read_calls == 2
    assert capture.grab_calls == capture.retrieve_calls == 0
    assert controller.state()["dropped_frames"] == 0
    assert controller.state()["inference_fps"] == pytest.approx(2.0)
    controller.close()


def test_video_realtime_drops_intermediate_frames_when_inference_is_slow(tmp_path):
    controller, capture, clock = _open_pacing_controller(tmp_path)
    first = controller.read_frame()
    clock.advance(0.35)
    current = controller.read_frame()

    assert first is not None and first[1] == 0.0
    assert current is not None and current[1] == pytest.approx(0.3)
    assert int(current[0][0, 0, 0]) == 3
    assert capture.read_calls == 1
    assert capture.grab_calls == 3 and capture.retrieve_calls == 1
    assert controller.state()["source_skipped_frames"] == 2
    assert controller.state()["dropped_frames"] == 1
    assert clock.value == pytest.approx(0.35)
    controller.close()


def test_late_realtime_tick_still_displays_last_source_frame(tmp_path):
    controller, _, clock = _open_pacing_controller(tmp_path, fps=10, frame_count=10)
    try:
        assert controller.read_frame()[1] == 0
        clock.advance(1.5)
        frame, ts = controller.read_frame()
        assert int(frame[0, 0, 0]) == 9 and ts == pytest.approx(.9)
        assert controller.read_frame() is None and controller.state()["eof"]
    finally:
        controller.close()


def test_disabling_realtime_keeps_every_video_frame_and_invalid_fps_falls_back(tmp_path):
    controller, capture, clock = _open_pacing_controller(tmp_path, fps=float("nan"))
    assert controller.state()["video_fps"] == 30.0
    controller.control("realtime_sync", realtime_sync=False)
    assert controller.read_frame()[1] == 0.0
    clock.advance(2.0)
    second = controller.read_frame()
    assert second is not None and second[1] == pytest.approx(1.0 / 30.0)
    assert int(second[0][0, 0, 0]) == 1
    assert capture.read_calls == 2
    assert capture.grab_calls == capture.retrieve_calls == 0
    assert controller.state()["dropped_frames"] == 0
    controller.close()


def test_video_pause_resume_freezes_wall_clock_without_skipping(tmp_path):
    controller, capture, clock = _open_pacing_controller(tmp_path)
    assert controller.read_frame()[1] == 0.0
    clock.advance(0.04)
    paused = controller.control("pause")
    assert paused["elapsed_play_sec"] == pytest.approx(0.04)

    clock.advance(10.0)
    controller.control("play")
    resumed_frame = controller.read_frame()
    assert resumed_frame is not None and resumed_frame[1] == pytest.approx(0.1)
    assert int(resumed_frame[0][0, 0, 0]) == 1
    assert capture.grab_calls == 0
    assert controller.state()["dropped_frames"] == 0
    controller.close()


def test_pause_interrupts_a_realtime_pacing_wait(tmp_path):
    controller, _capture, _clock = _open_pacing_controller(tmp_path, fps=1.0)
    controller.read_frame()
    waiting = threading.Event()
    original_wait = controller._condition.wait

    def report_wait(timeout):
        waiting.set()
        original_wait(timeout=max(0.0, timeout))

    controller._wait_locked = report_wait
    result = []
    reader = threading.Thread(target=lambda: result.append(controller.read_frame()))
    reader.start()
    assert waiting.wait(timeout=1.0)
    controller.control("pause")
    reader.join(timeout=0.5)
    assert not reader.is_alive()
    assert result == [None]
    controller.close()


def test_video_step_reads_exactly_one_frame_and_reanchors_playhead(tmp_path):
    controller, capture, clock = _open_pacing_controller(tmp_path)
    assert controller.read_frame()[1] == 0.0
    controller.control("pause")
    clock.advance(5.0)
    controller.control("step")
    stepped = controller.read_frame()

    assert stepped is not None and stepped[1] == pytest.approx(0.1)
    assert int(stepped[0][0, 0, 0]) == 1
    assert capture.read_calls == 2
    assert capture.grab_calls == capture.retrieve_calls == 0
    assert controller.state()["playing"] is False
    assert controller.state()["elapsed_play_sec"] == pytest.approx(0.1)
    assert clock.value == pytest.approx(5.0)
    controller.close()


def test_camera_reader_keeps_only_latest_frame_and_counts_drops(tmp_path):
    exhausted = threading.Event()

    class FastCamera:
        def __init__(self, _source):
            self.index = 0
            self.released = False

        def isOpened(self):
            return True

        def get(self, _prop):
            return 0.0

        def read(self):
            if self.index >= 50:
                exhausted.set()
                return False, None
            value = self.index
            self.index += 1
            return True, np.full((2, 2, 3), value, dtype=np.uint8)

        def release(self):
            self.released = True

    capture = FastCamera(0)
    controller = MediaStreamController(lambda _source: capture)
    state = controller.open_camera(0)
    assert state["kind"] == "camera"
    assert exhausted.wait(timeout=1.0)

    latest = controller.read_frame()
    assert latest is not None
    assert int(latest[0][0, 0, 0]) == 49
    assert latest[1] > 0.0
    assert controller.state()["display_dropped_frames"] == 49
    assert controller.state()["dropped_frames"] == 49
    controller.close()
    assert capture.released is True


def test_realtime_display_keeps_frame_cadence_while_ai_takes_150ms(tmp_path):
    controller, _capture, _clock = _open_pacing_controller(
        tmp_path, fps=30.0, frame_count=12, fake_clock=False
    )
    stop_event = threading.Event()
    infer_started = threading.Event()
    inferred = []

    class SlowDemoEngine:
        def process_frame(self, frame, timestamp_sec, *, sync=False):
            assert sync is False
            infer_started.set()
            time.sleep(0.15)
            inferred.append((int(frame[0, 0, 0]), timestamp_sec))

    engine = SlowDemoEngine()

    def infer_latest():
        while not stop_event.is_set():
            item = controller.wait_for_latest_input(stop_event)
            if item is None:
                continue
            frame, timestamp, _frame_idx, _generation = item
            engine.process_frame(frame, timestamp, sync=False)

    worker = threading.Thread(target=infer_latest, daemon=True)
    worker.start()
    display_times = []
    displayed = []
    dropped_frames = 0
    try:
        for _ in range(9):
            item = controller.read_display_frame()
            assert item is not None
            frame, timestamp, decoupled, _generation = item
            assert decoupled is True
            displayed.append((int(frame[0, 0, 0]), timestamp))
            display_times.append(time.monotonic())
        assert infer_started.wait(timeout=0.5)
        dropped_frames = controller.state()["dropped_frames"]
    finally:
        stop_event.set()
        controller.clear_pending_input()
        worker.join(timeout=0.5)
        controller.close()

    intervals = np.diff(display_times)
    assert len(displayed) == 9
    assert np.median(intervals) == pytest.approx(1.0 / 30.0, abs=0.015)
    assert max(intervals) < 0.10  # well below the simulated 150ms model latency
    assert dropped_frames > 0
    assert inferred  # AI ran independently while display kept its cadence.


def test_camera_without_frames_returns_control_to_mjpeg_loop():
    class EmptyCapture:
        def isOpened(self):
            return True

        def get(self, _prop):
            return 0.0

        def read(self):
            return False, None

        def release(self):
            pass

    controller = MediaStreamController(lambda _source: EmptyCapture())
    controller.open_camera("rtsp://camera.invalid/live")
    started = time.monotonic()
    try:
        assert controller.read_display_frame() is None
        assert time.monotonic() - started < 0.5
    finally:
        controller.close()


def test_first_video_frame_after_load_does_not_reload_pipeline(tmp_path):
    app, weights = _make_app(tmp_path, capture_factory=lambda source: _PacingCapture(source, fps=30, frame_count=20))
    _write_weights(weights, {"m1", "m2", "m3"})
    from demo.registry import selection_from_preset

    selection = selection_from_preset(
        "yolo_ppocr",
        weights_dir=weights,
        base_config_path=Path("configs/config.yaml").resolve(),
        plate_rules_path=Path("configs/plate_rules.yaml").resolve(),
    )
    app.state.engine.load(selection, pipeline_factory=_pipeline_factory)
    app.state.pipeline_generation = 1
    app.state.pipeline_stream_generation = app.state.stream.state()["generation"]
    app.state.pipeline_dirty = False
    app.state.render_context = (app.state.engine.selection, app.state.engine.runtime_config)
    load_calls = []
    original_load = app.state.engine.load

    def count_load(*args, **kwargs):
        load_calls.append(1)
        return original_load(*args, **kwargs)

    app.state.engine.load = count_load

    clip = tmp_path / "samples" / "first_frame.mp4"
    clip.parent.mkdir(parents=True, exist_ok=True)
    clip.write_bytes(b"video")
    processed = threading.Event()
    render_flags = []
    original_process = app.state.engine.process_frame

    def observe_process(*args, **kwargs):
        render_flags.append(kwargs.get("render_annotated"))
        output = original_process(*args, **kwargs)
        processed.set()
        return output

    app.state.engine.process_frame = observe_process
    try:
        app.state.stream.open_video(clip)
        app.state.start_inference_worker()
        item = app.state.stream.read_display_frame()
        assert item is not None and item[2] is True
        assert processed.wait(timeout=2.0)
        assert load_calls == []
        assert render_flags == [False]
    finally:
        app.state.inference_stop.set()
        app.state.stream.stop()
        app.state.stream.clear_pending_input()
        if app.state.inference_thread is not None:
            app.state.inference_thread.join(timeout=2.0)
        app.state.stream.close()
        app.state.engine.close()
def test_switching_video_resets_dirty_pipeline_without_reloading_models(tmp_path):
    app, weights = _make_app(
        tmp_path,
        capture_factory=lambda source: _PacingCapture(source, fps=60, frame_count=40),
    )
    _write_weights(weights, {"m1", "m2", "m3"})
    _load_app_for_runtime_tests(app, weights)
    load_calls = []
    original_load = app.state.engine.load

    def count_load(*args, **kwargs):
        load_calls.append(1)
        return original_load(*args, **kwargs)

    app.state.engine.load = count_load
    reset_calls = []
    app.state.engine.pipeline.reset = lambda: reset_calls.append("reset")
    clip_a = tmp_path / "samples" / "a.mp4"
    clip_b = tmp_path / "samples" / "b.mp4"
    clip_a.write_bytes(b"a")
    clip_b.write_bytes(b"b")
    try:
        first = app.state.stream.open_video(clip_a, realtime_sync=False)
        assert first["realtime_sync"] is False
        assert _first_mjpeg_chunk(app).startswith(b"--frame")
        assert app.state.pipeline_dirty is True

        second = app.state.stream.open_video(clip_b, realtime_sync=False)
        assert second["realtime_sync"] is False
        assert _first_mjpeg_chunk(app).startswith(b"--frame")
        assert reset_calls == ["reset"]
        assert app.state.pipeline_dirty is True
        assert load_calls == []
    finally:
        app.state.inference_stop.set()
        app.state.stream.stop()
        app.state.stream.clear_pending_input()
        if app.state.inference_thread is not None:
            app.state.inference_thread.join(timeout=2.0)
        app.state.stream.close()
        app.state.engine.close()


def test_infer_image_resets_dirty_pipeline_and_marks_it_dirty_without_reload(tmp_path):
    app, weights = _make_app(tmp_path)
    _write_weights(weights, {"m1", "m2", "m3"})
    _load_app_for_runtime_tests(app, weights)
    reset_calls = []
    app.state.engine.pipeline.reset = lambda: reset_calls.append("reset")
    load_calls = []
    original_load = app.state.engine.load
    app.state.engine.load = lambda *args, **kwargs: (load_calls.append("load"), original_load(*args, **kwargs))[1]

    image = np.full((24, 32, 3), (20, 80, 160), dtype=np.uint8)
    try:
        app.state.pipeline_dirty = True
        first = app.state.run_image_pipeline(image)
        assert first["mode"] == "traffic"
        assert reset_calls == ["reset"]
        assert app.state.pipeline_dirty is True

        second = app.state.run_image_pipeline(image)
        assert second["mode"] == "traffic"
        assert reset_calls == ["reset", "reset"]
        assert app.state.pipeline_dirty is True
        assert load_calls == []
    finally:
        app.state.stream.close()
        app.state.engine.close()
        app.state.captures.close()


def test_seek_to_paused_frame_reanchors_timestamp_and_generation(tmp_path):
    controller, _, clock = _open_pacing_controller(tmp_path, fps=10, frame_count=10)
    try:
        controller.read_frame()
        controller.control("pause")
        old = controller.state()["generation"]
        state = controller.control("seek", frame_idx=6)
        assert state["generation"] != old and not state["playing"]
        frame, timestamp, decoupled, _ = controller.read_display_frame()
        assert int(frame[0, 0, 0]) == 6 and not decoupled
        assert timestamp == pytest.approx(0.6)
        assert controller.read_display_frame() is None
        clock.advance(10)
        controller.control("play")
        assert controller.read_frame()[1] == pytest.approx(0.7)
        with pytest.raises(ValueError):
            controller.control("seek", frame_idx=10)
    finally:
        controller.close()


def test_mjpeg_uses_pixels_and_id_from_same_completed_inference(tmp_path, monkeypatch):
    app, weights = _make_app(tmp_path)
    _write_weights(weights)
    _load_app_for_runtime_tests(app, weights)
    state = app.state
    generation = state.stream.state()["generation"]
    frames = [np.full((32, 40, 3), i, np.uint8) for i in range(16)]
    out = state.engine.process_frame(frames[2], .2, render_annotated=False)
    clock = _FakeClock()
    monkeypatch.setattr("demo.server.time.monotonic", clock.monotonic)
    packets = iter((frame, i / 10, True, generation, i) for i, frame in enumerate(frames))
    monkeypatch.setattr(state.stream, "read_display_packet", lambda: next(packets))
    def draw(frame, result, private):
        assert frame is frames[2] and result is out
        return frame + 100

    monkeypatch.setattr("demo.server._annotate_stream_frame", draw)
    try:
        step = state.make_next_mjpeg_chunk(generation, True)
        displayed = []
        for i in range(len(frames)):
            if i == 6:  # The reader is four frames ahead when frame 2 finishes inference.
                state.latest_frame_key = (state.pipeline_generation, generation, 2)
                state.latest_frame_result = out
            if i == 8:  # A late result from an older session must not paint frame 5.
                state.latest_frame_key = (state.pipeline_generation, generation - 1, 5)
            chunk = step()
            if chunk:
                header, data = chunk.split(b"\r\n\r\n", 1)
                idx = int(header.split(b"X-Frame-Id: ")[1])
                image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                np.testing.assert_array_equal(image, frames[idx] + (100 if idx == 2 else 0))
                displayed.append(idx)
            clock.advance(.1)
        assert displayed[:7] == list(range(7))
    finally:
        state.engine.close()
        state.stream.close()


@pytest.mark.parametrize("locked", [True, False])
def test_fullframe_overlay_only_marks_the_observed_plate(tmp_path, locked):
    from demo.server import _annotate_stream_frame

    app, weights = _make_app(tmp_path)
    _write_weights(weights)
    _load_app_for_runtime_tests(app, weights)
    image = np.zeros((90, 150, 3), np.uint8)
    try:
        result = app.state.engine.process_frame(image, 0, render_annotated=False)
        result.mode = "traffic_fullframe"
        v, = result.vehicles
        v.vehicle_box_xyxy = (5, 5, 145, 85)
        v.plate_box_xyxy, v.is_locked = (45, 49, 93, 68), locked
        display = _annotate_stream_frame(image, result, False)
        assert not display[5].any() and not display[85].any()
        assert not display[55, 50:90].any() and not image.any()
        blue, green, red = map(int, display[68, 60])
        assert green > 150
        if locked:
            assert green > 2 * red and green > 2 * blue
        else:
            assert red > 150 and blue < 20
        assert display[30:48].any()  # OCR label above the plate.
    finally:
        app.state.stream.close()
        app.state.engine.close()


def test_fullframe_history_deduplicates_new_ids_and_replaces_better_image(tmp_path):
    app, weights = _make_app(tmp_path)
    _write_weights(weights)
    _load_app_for_runtime_tests(app, weights)
    state = app.state
    history = state.captures
    image = np.full((32, 40, 3), 70, np.uint8)
    out = state.engine.process_frame(image, 0, render_annotated=False)
    out.mode = "traffic_fullframe"
    vehicle = out.vehicles[0]
    vehicle.vehicle_box_xyxy = None
    def observe(track_id, ts, score):
        vehicle.track_id, vehicle.snapshot_score = track_id, score
        out.timestamp_sec = ts
        history.observe(1, image, out)
        history._jobs.join()
        return history.snapshot()["records"]

    try:
        first, = observe(1, 0.0, .72)
        duplicate, = observe(2, 4.0, .74)
        assert duplicate == first
        image.fill(215)
        better, = observe(2, 5.0, 1.12)
        assert better["capture_id"] == first["capture_id"]
        assert better["primary_image_url"] != first["primary_image_url"]
        assert history.image_path(Path(first["primary_image_url"]).name) is None
        saved = cv2.imread(str(history.image_path(Path(better["primary_image_url"]).name)))
        assert saved.mean() == pytest.approx(215, abs=1)
        later, original = observe(3, 13.1, .93)
        assert later["capture_id"] != original["capture_id"]
    finally:
        history.close()
        state.engine.close()
        state.stream.close()


def test_traffic_history_deduplicates_normalized_plate_across_track_ids(tmp_path):
    app, weights = _make_app(tmp_path)
    _write_weights(weights)
    _load_app_for_runtime_tests(app, weights)
    state = app.state
    history = state.captures
    frame = np.full((32, 40, 3), 80, np.uint8)
    out = state.engine.process_frame(frame, 0, render_annotated=False)
    vehicle = out.vehicles[0]
    try:
        for scope, tid, ts, plate, count in [
            (1, 1, 0, "30A12345", 1), (1, 2, 8, "30A-123.45", 1),
            (1, 3, 16.1, "30A12345", 2), (2, 1, 0, "30A12345", 3),
        ]:
            vehicle.track_id, vehicle.plate_text = tid, plate
            out.timestamp_sec = ts
            history.observe(scope, frame, out)
            history._jobs.join()
            assert len(history.snapshot()["records"]) == count
    finally:
        history.close()
        state.engine.close()
        state.stream.close()


def test_cli_track_json_keeps_existing_schema_with_demo_evidence():
    from edge_alpr.cli import _jsonable

    track = _traffic_result().tracks[0]
    track.raw_text = "3OA12345"
    track.observed_plate_box_xyxy = track.plate_box_xyxy
    public = _jsonable(track)
    assert public["plate_text"] == "30A12345"
    assert public["plate_box_xyxy"] == [10, 17, 31, 25]
    assert "raw_text" not in public and "observed_plate_box_xyxy" not in public


@pytest.mark.parametrize("mode", ["traffic", "traffic_fullframe"])
def test_capture_on_first_lock_writes_padded_images_off_thread(tmp_path, monkeypatch, mode):
    from demo.captures import CaptureHistory

    app, weights = _make_app(tmp_path)
    _write_weights(weights)
    _load_app_for_runtime_tests(app, weights)
    frame = np.full((32, 40, 3), 90, dtype=np.uint8)
    out = app.state.engine.process_frame(frame, 0, render_annotated=False)
    out.mode = mode
    vehicle = out.vehicles[0]
    assert vehicle.vehicle_crop_bgr is vehicle.plate_crop_bgr is None
    vehicle.raw_text = "3OA12345"
    vehicle.is_locked = False
    history = CaptureHistory(tmp_path / "photos", limit=2)
    encoding, release = threading.Event(), threading.Event()
    encode = cv2.imencode

    def delayed_encode(ext, image, params):
        assert threading.current_thread() is not threading.main_thread()
        assert params == [cv2.IMWRITE_JPEG_QUALITY, 85]
        encoding.set()
        assert release.wait(3)
        return encode(ext, image, params)

    monkeypatch.setattr(cv2, "imencode", delayed_encode)
    try:
        history.observe(1, frame, out)
        assert not history.snapshot()["records"] and not history.directory.exists()
        vehicle.is_locked = True
        history.observe(1, frame, out)
        assert encoding.wait(1)
        history.observe(1, frame, out)
        assert history.snapshot()["records"] == []
        frame[:] = 0  # The writer owns its pixels.
        release.set()
        history._jobs.join()
        first, = history.snapshot()["records"]
        assert first["raw_text"] == "3OA12345" and first["plate_text"] == "30A12345"
        sizes = []
        for kind in ("primary", "detail"):
            image = cv2.imread(str(history.image_path(Path(first[f"{kind}_image_url"]).name)))
            assert image.mean() == pytest.approx(90)
            sizes.append(image.shape[:2])
        assert sizes == ([(32, 40), (12, 29)] if mode == "traffic" else [(12, 31), (32, 40)])
        for scope in (2, 3):
            history.observe(scope, frame, out)
            history._jobs.join()
        assert len(history.snapshot()["records"]) == 2
        assert history.get(first["capture_id"]) is None
        assert len(list(history.directory.glob("*.jpg"))) == 4
        history.clear()
        history.observe(3, frame, out)
        assert not history.snapshot()["records"]
        assert not list(history.directory.glob("*.jpg"))
    finally:
        release.set()
        history.close()
        app.state.engine.close()
        app.state.stream.close()


@pytest.mark.skipif(not _TESTCLIENT_AVAILABLE, reason="TestClient requires a local socketpair")
def test_history_api_returns_clean_frame_metadata_and_removes_jpegs(tmp_path):
    app, weights = _make_app(tmp_path)
    _write_weights(weights)
    with TestClient(app) as client:
        assert client.post("/api/session/load", json={"preset_id": "yolo_ppocr"}).is_success
        pixels = np.full((32, 40, 3), 82, np.uint8)
        _, png = cv2.imencode(".png", pixels)
        response = client.post("/api/infer/image?include_crops=false",
                               files={"file": ("scene.png", png.tobytes(), "image/png")})
        assert response.is_success
        data = response.json()
        jpeg = np.frombuffer(base64.b64decode(data["annotated_image_base64"]), np.uint8)
        np.testing.assert_array_equal(cv2.imdecode(jpeg, cv2.IMREAD_COLOR), pixels)
        latest = client.get("/api/stream/latest")
        assert "base64" not in latest.text and latest.json()["frame_hw"] == [32, 40]
        assert latest.json()["vehicles"][0]["vehicle_box"] == [2, 3, 38, 29]
        app.state.captures._jobs.join()
        row, = client.get("/api/history").json()["records"]
        assert client.get("/api/history/" + row["capture_id"]).json() == row
        for key in ("primary_image_url", "detail_image_url"):
            image = client.get(row[key])
            assert image.is_success and image.headers["content-type"] == "image/jpeg"
        assert client.get("/api/captures/unrelated.jpg").status_code == 404
        assert client.delete("/api/history").json()["records"] == []
        assert client.get(row["primary_image_url"]).status_code == 404


@pytest.mark.skipif(not _TESTCLIENT_AVAILABLE, reason="TestClient requires a local socketpair")
def test_switching_traffic_mode_keeps_source_and_invalidates_old_result(tmp_path):
    app, weights = _make_app(tmp_path, capture_factory=lambda src: _PacingCapture(src, fps=30, frame_count=10))
    _write_weights(weights)
    sample = tmp_path / "samples" / "scene.mp4"
    sample.touch()
    with TestClient(app) as client:
        assert client.post("/api/session/load", json={"mode": "traffic"}).is_success
        assert client.post("/api/stream/video", json={"path": str(sample), "realtime_sync": False}).is_success
        stream = app.state.stream.state()
        assert app.state.make_next_mjpeg_chunk(stream["generation"], True)()
        assert app.state.latest_frame_result is not None
        assert client.post("/api/session/load", json={"mode": "traffic_fullframe", "keep_source": True}).is_success
        latest = client.get("/api/stream/latest").json()
        assert latest["ready"] is False and not app.state.history
        assert latest["stream"]["source"] == stream["source"] and latest["stream"]["current_frame_idx"] == 0
        assert latest["stream"]["generation"] > stream["generation"]
        assert latest["stream"]["inference_fps"] == 0


def test_fullframe_capture_uses_observed_plate_and_clear_discards_inflight_write(tmp_path, monkeypatch):
    app, weights = _make_app(tmp_path)
    _write_weights(weights)
    _load_app_for_runtime_tests(app, weights)
    frame = np.zeros((32, 48, 3), np.uint8)
    frame[4:12, 32:44] = 240
    out = app.state.engine.process_frame(frame, 0, render_annotated=False)
    out.mode = "traffic_fullframe"
    out.vehicles[0].observed_plate_box_xyxy = (32, 4, 44, 12)
    history = app.state.captures
    ready, resume = threading.Event(), threading.Event()
    try:
        history.observe(1, frame, out)
        history._jobs.join()
        row, = history.snapshot()["records"]
        primary = cv2.imread(str(history.image_path(Path(row["primary_image_url"]).name)))
        assert primary.shape[:2] == (12, 18) and primary[6, 9, 0] > 230
        encode = cv2.imencode

        def delayed(*args):
            ready.set()
            assert resume.wait(3)
            return encode(*args)

        monkeypatch.setattr(cv2, "imencode", delayed)
        history.observe(2, frame, out)
        assert ready.wait(1)
        history.clear()
        resume.set()
        history._jobs.join()
        assert history.snapshot()["records"] == [] and not list(history.directory.glob("*.jpg"))
    finally:
        resume.set()
        history.close()
        app.state.stream.close()
        app.state.engine.close()


def _provisional_output(tmp_path, frame):
    app, weights = _make_app(tmp_path)
    _write_weights(weights)
    _load_app_for_runtime_tests(app, weights)
    output = app.state.engine.process_image(frame, render_annotated=False)
    vehicle = output.vehicles[0]
    vehicle.is_locked = False
    vehicle.provisional_ready = True
    vehicle.provisional_score = 0.93
    return app, output


def test_single_high_quality_traffic_read_flushes_after_track_exit(tmp_path):
    from demo.captures import CaptureHistory

    frame = np.full((32, 40, 3), 110, dtype=np.uint8)
    app, output = _provisional_output(tmp_path, frame)
    output.timestamp_sec = 0.0
    history = CaptureHistory(tmp_path / "provisional")
    try:
        history.observe(1, frame, output)
        assert set(history._pending_by_track) == {output.vehicles[0].track_id}
        pending = history._pending_by_track[output.vehicles[0].track_id]
        assert pending.primary[0] is not frame
        assert not np.shares_memory(pending.primary[0], frame)
        assert not history.snapshot()["records"]

        output.vehicles = []
        output.timestamp_sec = 0.59
        history.observe(1, frame, output)
        assert not history.snapshot()["records"]
        output.timestamp_sec = 0.61
        history.observe(1, frame, output)
        history._jobs.join()
        row, = history.snapshot()["records"]
        assert row["plate_text"] == "30A12345"
        assert row["is_locked"] is False
        assert len(list(history.directory.glob("*.jpg"))) == 2
    finally:
        history.close()
        app.state.captures.close()
        app.state.engine.close()
        app.state.stream.close()


def test_low_quality_provisional_candidate_is_not_saved_on_exit(tmp_path):
    from demo.captures import CaptureHistory
    from edge_alpr.plate.voting import PlateVoteAggregator
    from edge_alpr.types import PlateObservation

    frame = np.full((32, 40, 3), 110, dtype=np.uint8)
    app, output = _provisional_output(tmp_path, frame)
    with Path("configs/config.yaml").open(encoding="utf-8") as stream:
        voting_cfg = yaml.safe_load(stream)["voting"]
    with Path("configs/plate_rules.yaml").open(encoding="utf-8") as stream:
        rules_cfg = yaml.safe_load(stream)
    status = PlateVoteAggregator(voting_cfg, rules_cfg).update(
        output.vehicles[0].track_id,
        PlateObservation(
            track_id=output.vehicles[0].track_id,
            ts=0.0,
            raw_text="30K12345",
            clean_text="30K12345",
            ocr_conf_mean=0.60,
            ocr_conf_min=0.50,
            sharpness=40.0,
        ),
        0.0,
        "car",
    )
    assert status.accepted and not status.provisional_ready
    output.vehicles[0].provisional_ready = status.provisional_ready
    output.vehicles[0].provisional_score = status.provisional_score
    history = CaptureHistory(tmp_path / "low-quality")
    try:
        history.observe(1, frame, output)
        output.vehicles = []
        output.timestamp_sec = 0.7
        history.observe(1, frame, output)
        assert history.snapshot()["records"] == []
        assert not history._pending_by_track
    finally:
        history.close()
        app.state.captures.close()
        app.state.engine.close()
        app.state.stream.close()


def test_locked_result_replaces_pending_path_without_duplicate_capture(tmp_path):
    from demo.captures import CaptureHistory

    frame = np.full((32, 40, 3), 110, dtype=np.uint8)
    app, output = _provisional_output(tmp_path, frame)
    history = CaptureHistory(tmp_path / "lock-on-exit")
    try:
        history.observe(1, frame, output)
        output.vehicles[0].is_locked = True
        output.vehicles[0].provisional_ready = False
        output.timestamp_sec = 0.2
        history.observe(1, frame, output)
        history._jobs.join()
        output.timestamp_sec = 0.3
        history.observe(1, frame, output)
        history._jobs.join()
        assert len(history.snapshot()["records"]) == 1
        assert output.vehicles[0].track_id not in history._pending_by_track
    finally:
        history.close()
        app.state.captures.close()
        app.state.engine.close()
        app.state.stream.close()


def test_capture_history_removes_orphan_session_jpegs_on_start(tmp_path):
    from demo.captures import CaptureHistory

    directory = tmp_path / "old-photos"
    directory.mkdir()
    (directory / ("a" * 32 + "-primary.jpg")).write_bytes(b"orphan")
    (directory / ("a" * 32 + "-detail.jpg")).write_bytes(b"orphan")
    (directory / "unrelated.jpg").write_bytes(b"keep")
    history = CaptureHistory(directory)
    try:
        assert not (directory / ("a" * 32 + "-primary.jpg")).exists()
        assert not (directory / ("a" * 32 + "-detail.jpg")).exists()
        assert (directory / "unrelated.jpg").exists()
    finally:
        history.close()


def test_pending_provisional_crops_clear_on_scope_change_clear_and_close(tmp_path):
    from demo.captures import CaptureHistory

    frame = np.full((32, 40, 3), 110, dtype=np.uint8)
    app, output = _provisional_output(tmp_path, frame)
    history = CaptureHistory(tmp_path / "pending-cleanup")
    history.observe(1, frame, output)
    assert history._pending_by_track
    output.vehicles[0].provisional_ready = False
    history.observe(2, frame, output)
    assert not history._pending_by_track

    output.vehicles[0].provisional_ready = True
    history.observe(2, frame, output)
    assert history._pending_by_track
    history.clear()
    assert not history._pending_by_track

    history.observe(2, frame, output)
    assert history._pending_by_track
    history.close()
    assert not history._pending_by_track
    app.state.captures.close()
    app.state.engine.close()
    app.state.stream.close()
