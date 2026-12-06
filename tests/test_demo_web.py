from __future__ import annotations

import base64
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from demo.engine import DemoEngine
from demo.pretrained_adapter import (
    COCO_TO_VN_VEHICLE,
    EmptyPlateDetector,
    EmptyPlateRecognizer,
    PretrainedPersonDetector,
    build_pretrained_pipeline_factory,
)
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
    selected_modules = modules or {"m1", "m2", "m3", "m4"}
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
            if module == "m3":
                meta["charset"] = "0123456789ABCDEFGHKLMNPRSTUVXYZ"
            else:
                meta["class_names"] = ["stub"]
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
    from edge_alpr.types import FrameResult, SecurityFaceBox

    class StubPipeline:
        def __init__(self):
            self.cfg = cfg
            self.closed = False

        def process_image(self, frame):
            return self.result(frame, 0.0)

        def process_frame(self, frame, timestamp_sec=None, *, sync=False):
            return self.result(frame, timestamp_sec or 0.0)

        def result(self, frame, timestamp):
            if cfg["app"]["mode"] == "security":
                return FrameResult(
                    frame_idx=1,
                    timestamp_sec=float(timestamp),
                    tracks=[],
                    timing_ms={"m4": 0.8, "total": 1.0},
                    mode="security",
                    security_faces=[SecurityFaceBox(
                        face_id=4,
                        face_box_xyxy=np.asarray([4, 5, 20, 24], dtype=np.float32),
                        conf=0.88,
                        is_estimated=False,
                    )],
                    fps=20.0,
                )
            return _traffic_result()

        def shutdown(self):
            self.closed = True

    return StubPipeline()


def _make_app(
    tmp_path: Path,
    *,
    weights_name: str = "weights",
    pretrained_builder=None,
    capture_factory=None,
):
    weights = tmp_path / weights_name
    weights.mkdir(parents=True, exist_ok=True)
    (tmp_path / "samples").mkdir(parents=True, exist_ok=True)
    app = create_app(
        weights_dir=weights,
        samples_dir=tmp_path / "samples",
        base_config_path=Path("configs/config.yaml").resolve(),
        plate_rules_path=Path("configs/plate_rules.yaml").resolve(),
        engine=DemoEngine(),
        pipeline_factory=_pipeline_factory,
        pretrained_factory_builder=pretrained_builder or (lambda path: _pipeline_factory),
        capture_factory=capture_factory,
    )
    return app, weights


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
        assert "Edge ALPR v5.1" in home.text
        assert client.get("/static/styles.css").status_code == 200

        state = client.get("/api/state").json()
        assert len(state["presets"]) == 5
        assert {preset["preset_id"] for preset in state["presets"]} >= {
            "yolo_ppocr", "dfine_ppocr", "yolo_lprnet", "dfine_lprnet", "security_face"
        }
        pretrained = client.post("/api/session/pretrained", json={})
        assert pretrained.status_code == 200
        assert pretrained.json()["pretrained"] is True
        assert "Trọng số gốc Pretrained (COCO)" in pretrained.json()["banner"]
        assert client.get("/api/state").json()["session"]["loaded"] is True

        missing = client.post("/api/session/load", json={"preset_id": "yolo_ppocr"})
        assert missing.status_code == 400
        assert "Thiếu trọng số ONNX" in missing.json()["detail"]

        _write_weights(weights, {"m1", "m2", "m3", "m4"})
        state = client.get("/api/state").json()
        assert {module: len(state["weights"][module]) for module in ("m1", "m2", "m3", "m4")} == {
            "m1": 2, "m2": 1, "m3": 2, "m4": 1
        }
        assert all(item["status"] == "ready" for module in state["weights"].values() for item in module)

        loaded = client.post("/api/session/load", json={"preset_id": "yolo_ppocr"})
        assert loaded.status_code == 200
        assert loaded.json()["ok"] is True
        assert loaded.json()["pretrained"] is False
        state = client.get("/api/state").json()
        assert state["session"]["loaded"] is True
        assert state["session"]["banner"] is None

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

        privacy = client.post("/api/session/privacy", json={"blur_plates": True, "blur_faces": False})
        assert privacy.status_code == 200
        assert privacy.json()["blur_plates"] is True
        jsonl = client.get("/api/export/jsonl")
        assert jsonl.status_code == 200 and '"plate_display": "30A-123.45"' in jsonl.text
        csv_result = client.get("/api/export/csv")
        assert csv_result.status_code == 200 and "30A-123.45" in csv_result.text

        loaded = client.post("/api/session/load", json={"preset_id": "security_face"})
        assert loaded.status_code == 200
        security_pixels = np.full((32, 40, 3), 80, dtype=np.uint8)
        ok, security_png = cv2.imencode(".png", security_pixels)
        assert ok
        response = client.post(
            "/api/infer/image",
            files={"file": ("face.png", security_png.tobytes(), "image/png")},
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data["faces"]) == 1
        face = data["faces"][0]
        assert face["face_id"] == 4 and face["conf"] == 0.88
        assert base64.b64decode(face["face_crop_base64"])
        assert not data["vehicles"]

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


def test_pretrained_hybrid_maps_four_coco_classes_and_uses_safe_m2_m3_stubs(tmp_path):
    from edge_alpr.config import load_config

    class FakeBoxes:
        xyxy = np.asarray([
            [10, 10, 70, 70], [80, 10, 140, 70],
            [10, 90, 70, 150], [80, 90, 140, 150],
        ], dtype=np.float32)
        conf = np.asarray([0.91, 0.92, 0.94, 0.95], dtype=np.float32)
        cls = np.asarray([2, 3, 7, 5], dtype=np.float32)

    class FakeResult:
        boxes = FakeBoxes()

    class FakeYolo:
        def __init__(self):
            self.calls = []

        def predict(self, **kwargs):
            self.calls.append(kwargs)
            return [FakeResult()]

    model = FakeYolo()
    loaded = load_config(
        Path("configs/config.yaml").resolve(),
        Path("configs/plate_rules.yaml").resolve(),
    )
    cfg = loaded.inference
    cfg["m1"]["model_path"] = "yolo11n.pt"
    factory = build_pretrained_pipeline_factory(
        "yolo11n.pt", model_loader=lambda path: model,
    )
    pipeline = factory(cfg, loaded.plate_rules, weights_dir=tmp_path, enable_worker=False)
    detections = pipeline.vehicle_detector.detect(np.full((200, 240, 3), 100, dtype=np.uint8))
    assert COCO_TO_VN_VEHICLE == {2: "car", 3: "motorcycle", 7: "truck", 5: "bus"}
    assert [item.cls_id for item in detections] == [0, 1, 2, 3]
    assert [item.score for item in detections] == pytest.approx([0.91, 0.92, 0.94, 0.95])
    assert model.calls[0]["classes"] == [2, 3, 7, 5]
    assert isinstance(pipeline.plate_detector, EmptyPlateDetector)
    assert isinstance(pipeline.plate_recognizer, EmptyPlateRecognizer)
    assert len(factory.last_warnings) == 2
    pipeline.shutdown()


def test_pretrained_person_fallback_filters_to_person_and_returns_no_face_crops():
    from demo.pretrained_adapter import PRETRAINED_PERSON_WARNING

    class FakeBoxes:
        xyxy = np.asarray([[1, 2, 30, 38], [40, 2, 70, 38]], dtype=np.float32)
        conf = np.asarray([0.83, 0.99], dtype=np.float32)
        cls = np.asarray([0, 2], dtype=np.float32)

    class FakeResult:
        boxes = FakeBoxes()

    class FakeYolo:
        def predict(self, **kwargs):
            assert kwargs["classes"] == [0]
            return [FakeResult()]

    detector = PretrainedPersonDetector(FakeYolo(), {"m4": {"score_thresh": 0.2}})
    result = detector.detect_frame(np.zeros((50, 80, 3), dtype=np.uint8))
    assert len(result) == 1 and result[0][1] == pytest.approx(0.83)
    assert result[0][0].tolist() == [1.0, 2.0, 30.0, 38.0]
    assert "person fallback" in PRETRAINED_PERSON_WARNING
