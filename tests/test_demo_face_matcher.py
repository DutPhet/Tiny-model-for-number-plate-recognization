from __future__ import annotations

import csv
import io
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import demo.face_matcher as face_matcher_module
from demo.engine import DemoEngine
from demo.face_matcher import FaceMatcher
from demo.registry import DemoSelectionConfig
from demo.server import create_app
from edge_alpr.types import FrameResult, SecurityFaceBox


ROOT = Path(__file__).resolve().parents[1]


def _testclient_available() -> bool:
    """Avoid hanging this suite when Windows cannot create asyncio's self-pipe."""
    try:
        result = subprocess.run(
            [sys.executable, "-c", "import asyncio; asyncio.run(asyncio.sleep(0))"],
            capture_output=True,
            timeout=2,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False
    return result.returncode == 0


TESTCLIENT_AVAILABLE = _testclient_available()


def _synthetic_face(size: int = 96) -> np.ndarray:
    image = np.full((size, size, 3), (75, 115, 150), dtype=np.uint8)
    center = size // 2
    cv2.ellipse(image, (center, center), (size // 3, size * 2 // 5), 0, 0, 360, (165, 190, 215), -1)
    eye_y = size * 2 // 5
    cv2.circle(image, (size * 2 // 5, eye_y), max(2, size // 22), (12, 15, 20), -1)
    cv2.circle(image, (size * 3 // 5, eye_y), max(2, size // 22), (12, 15, 20), -1)
    cv2.line(image, (center, eye_y), (center - size // 20, size * 3 // 5), (40, 45, 50), max(2, size // 30))
    cv2.ellipse(image, (center, size * 2 // 3), (size // 6, size // 12), 0, 0, 180, (25, 30, 35), max(2, size // 35))
    checker = (np.indices((size, size)).sum(axis=0) % 2 * 18).astype(np.uint8)
    image[:, :, 0] = np.clip(image[:, :, 0].astype(np.int16) + checker.astype(np.int16), 0, 255)
    return image


def test_face_matcher_reference_lifecycle_auto_crop_and_fallback(monkeypatch, tmp_path):
    matcher = FaceMatcher(tmp_path / "weights")
    image = _synthetic_face(100)

    class DetectorStub:
        def detect_frame(self, _image):
            return [(np.asarray([20, 10, 85, 90], dtype=np.float32), 0.95)]

    cropped = matcher.add_reference(image, "Auto", detector=DetectorStub())
    assert cropped.auto_cropped is True
    assert cropped.crop_bgr.shape[:2] == (80, 65)
    assert [item.ref_id for item in matcher.list_references()] == [cropped.ref_id]

    monkeypatch.setattr(face_matcher_module, "_haar_crop", lambda _image: None)
    whole_image = matcher.add_reference(image, "Fallback")
    assert whole_image.auto_cropped is False
    assert whole_image.crop_bgr.shape == image.shape
    assert len(matcher.list_references()) == 2
    assert matcher.remove_reference(cropped.ref_id) is True
    assert matcher.remove_reference(cropped.ref_id) is False
    assert [item.name for item in matcher.list_references()] == ["Fallback"]
    matcher.clear()
    assert matcher.list_references() == []
    assert matcher.has_references() is False


@pytest.mark.parametrize("invalid", [-0.01, 1.01, float("nan"), True, False])
def test_face_matcher_rejects_invalid_thresholds(tmp_path, invalid):
    matcher = FaceMatcher(tmp_path / "weights")
    with pytest.raises(ValueError, match="ngưỡng|Ngưỡng"):
        matcher.set_threshold(invalid)


def test_face_matcher_similarity_threshold_and_opencv_feature_signature(monkeypatch, tmp_path):
    matcher = FaceMatcher(tmp_path / "weights")
    monkeypatch.setattr(face_matcher_module, "_haar_crop", lambda _image: None)
    face = _synthetic_face()
    matcher.add_reference(face, "Known")
    same = matcher.match(face)
    other = np.zeros_like(face)
    cv2.rectangle(other, (8, 8), (88, 88), (240, 20, 170), -1)
    different = matcher.match(other)
    assert same.score > different.score + 0.1
    assert same.is_match is True and same.ref_name == "Known"
    matcher.set_threshold(0.999)
    assert matcher.match(other).is_match is False

    class SFaceStub:
        def __init__(self):
            self.inputs = []

        def feature(self, aligned_image):
            self.inputs.append(aligned_image)
            assert aligned_image.shape == (112, 112, 3)
            return np.ones((1, 512), dtype=np.float32)

    sface = SFaceStub()
    sface_matcher = FaceMatcher(tmp_path / "sface")
    sface_matcher._sface = sface
    sface_matcher.backend_name = "sface_onnx"
    sface_matcher.add_reference(face, "SFace")
    assert len(sface.inputs) == 1
    assert sface_matcher.match(face).score == pytest.approx(1.0)


def _engine_for_security(matcher: FaceMatcher, *, capture_faces: bool, blur_faces: bool = False) -> DemoEngine:
    engine = DemoEngine(face_matcher=matcher)
    selection = DemoSelectionConfig(mode="security", capture_faces=capture_faces, blur_faces=blur_faces)
    runtime_cfg = {
        "privacy": {"blur_faces": blur_faces, "blur_kernel_ratio": 0.6},
        "m4": {"blur_pad_ratio": 0.15},
        "security": {"monitor_polygon": []},
        "display": {"max_label_iter": 8},
    }
    box = np.asarray([24, 24, 104, 104], dtype=np.float32)
    result = FrameResult(
        frame_idx=1,
        timestamp_sec=0.0,
        tracks=[],
        timing_ms={"m4": 1.0, "total": 1.0},
        mode="security",
        security_faces=[SecurityFaceBox(face_id=7, face_box_xyxy=box, conf=0.96)],
    )

    class PipelineStub:
        def process_frame(self, _frame, _timestamp_sec=None, *, sync=False):
            assert sync is True
            return result

    engine.pipeline = PipelineStub()
    engine.selection = selection
    engine.runtime_config = runtime_cfg
    engine.plate_rules = {}
    return engine


def _frame_with_face() -> tuple[np.ndarray, np.ndarray]:
    frame = np.full((128, 128, 3), 25, dtype=np.uint8)
    face = _synthetic_face(80)
    frame[24:104, 24:104] = face
    return frame, face


def test_demo_engine_captures_clear_crop_before_face_blur(tmp_path):
    frame, source_crop = _frame_with_face()
    engine = _engine_for_security(FaceMatcher(tmp_path / "weights"), capture_faces=True, blur_faces=True)
    output = engine.process_frame(frame, 0.0, sync=True)
    assert output.faces[0].face_crop_bgr is not None
    np.testing.assert_array_equal(output.faces[0].face_crop_bgr, source_crop)
    assert output.blur_faces_active is True
    blurred_region = output.annotated_bgr[34:94, 34:94]
    original_region = frame[34:94, 34:94]
    assert not np.array_equal(blurred_region, original_region)
    engine.close()


def test_demo_engine_anonymous_capture_and_reference_match(tmp_path, monkeypatch):
    monkeypatch.setattr(face_matcher_module, "_haar_crop", lambda _image: None)
    frame, source_crop = _frame_with_face()

    anonymous = _engine_for_security(FaceMatcher(tmp_path / "anonymous"), capture_faces=False)
    anonymous_output = anonymous.process_frame(frame, 0.0, sync=True)
    assert anonymous_output.faces[0].face_crop_bgr is None
    assert anonymous_output.summary_counts["matched_faces"] == 0
    anonymous.close()

    matcher = FaceMatcher(tmp_path / "matched")
    matcher.add_reference(source_crop, "Nguyen Van A")
    matched = _engine_for_security(matcher, capture_faces=False)
    output = matched.process_frame(frame, 0.0, sync=True)
    face = output.faces[0]
    assert face.face_crop_bgr is not None
    assert face.is_match is True
    assert face.matched_ref_name == "Nguyen Van A"
    assert output.summary_counts["matched_faces"] >= 1
    matched.close()


@pytest.mark.skipif(not TESTCLIENT_AVAILABLE, reason="TestClient cần asyncio socketpair; backend không khả dụng trong môi trường hiện tại")
def test_security_reference_api_config_delete_and_csv_columns(tmp_path):
    weights = tmp_path / "weights"
    samples = tmp_path / "samples"
    weights.mkdir()
    samples.mkdir()
    app = create_app(
        weights_dir=weights,
        samples_dir=samples,
        base_config_path=ROOT / "configs" / "config.yaml",
        plate_rules_path=ROOT / "configs" / "plate_rules.yaml",
    )
    image = _synthetic_face()
    ok, encoded = cv2.imencode(".png", image)
    assert ok

    with TestClient(app) as client:
        assert client.get("/api/security/references").json()["count"] == 0
        response = client.post(
            "/api/security/references",
            files={"file": ("reference.png", encoded.tobytes(), "image/png")},
            data={"name": "Reference A"},
        )
        assert response.status_code == 200
        reference_id = response.json()["reference"]["ref_id"]
        assert client.get("/api/security/references").json()["count"] == 1

        configured = client.post(
            "/api/security/config", json={"capture_faces": False, "threshold": 0.81}
        )
        assert configured.status_code == 200
        state = configured.json()["security_matcher"]
        assert state["capture_faces"] is False and state["threshold"] == pytest.approx(0.81)

        deleted = client.delete(f"/api/security/references/{reference_id}")
        assert deleted.status_code == 200
        assert deleted.json()["matcher"]["count"] == 0
        assert client.post(
            "/api/security/references",
            files={"file": ("reference.png", encoded.tobytes(), "image/png")},
            data={"name": "Reference B"},
        ).status_code == 200
        cleared = client.delete("/api/security/references")
        assert cleared.status_code == 200 and cleared.json()["matcher"]["count"] == 0

        csv_response = client.get("/api/export/csv")
        assert csv_response.status_code == 200
        header = next(csv.reader(io.StringIO(csv_response.text)))
        assert {"face_match_score", "face_is_match", "matched_ref_name"} <= set(header)
