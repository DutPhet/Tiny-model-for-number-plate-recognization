from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from demo.engine import DemoEngine, DemoFaceRecord, DemoVehicleRecord
from demo.registry import (
    ARCHITECTURES,
    PRESETS,
    DemoSelectionConfig,
    build_runtime_config,
    inspect_weight_file,
    list_candidates_for_module,
    scan_weights_dir,
    selection_from_preset,
    validate_selection,
)


def _write_model(
    directory: Path,
    module: str,
    arch: str,
    filename: str,
    input_hw: tuple[int, int],
    *,
    include_arch: bool = True,
) -> Path:
    path = directory / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"fake-onnx-data")
    metadata = {
        "module": module,
        "input_hw": list(input_hw),
        "class_names": ["placeholder"],
        "output_layout": "placeholder",
    }
    if include_arch:
        metadata["arch"] = arch
    path.with_suffix(".meta.json").write_text(json.dumps(metadata), encoding="utf-8")
    return path


def _write_required_weights(directory: Path, *, modules: set[str] | None = None) -> dict[str, Path]:
    requested = modules or {"m1", "m2", "m3", "m4"}
    paths: dict[str, Path] = {}
    for module in requested:
        for model in ARCHITECTURES[module]:
            paths[f"{module}:{model.arch}"] = _write_model(
                directory, model.runtime_module, model.arch, model.filename, model.input_hw
            )
    return paths


def test_weight_registry_scan_sidecar_compatibility_and_statuses(tmp_path):
    defaults = {item.filename: item for models in ARCHITECTURES.values() for item in models}
    default = defaults["vehicle_yolo11n.onnx"]
    ready = _write_model(
        tmp_path, default.runtime_module, default.arch, default.filename, default.input_hw,
        include_arch=False,
    )
    missing_meta = tmp_path / "custom.onnx"
    missing_meta.write_bytes(b"onnx")
    invalid = _write_model(tmp_path, "m1_vehicle", "lprnet", "invalid.onnx", (24, 94))
    missing = inspect_weight_file(tmp_path / "absent.onnx")

    candidates = {candidate.filename: candidate for candidate in scan_weights_dir(tmp_path)}
    assert candidates[ready.name].status == "ready"
    assert candidates[ready.name].arch == "yolo"  # v5.0 sidecar default
    assert candidates[ready.name].input_hw == (384, 640)
    assert candidates[ready.name].class_names == ("placeholder",)
    assert candidates[ready.name].size_mb > 0
    assert candidates[ready.name].is_default
    assert candidates[missing_meta.name].status == "missing_meta"
    assert candidates[invalid.name].status == "invalid_meta"
    assert missing.status == "missing_onnx" and not missing.exists
    assert missing.meta_exists is False

    missing_defaults = list_candidates_for_module(tmp_path / "empty", "m1", arch="dfine")
    assert len(missing_defaults) == 1
    assert missing_defaults[0].filename == "vehicle_dfine_n.onnx"
    assert missing_defaults[0].status == "missing_onnx"

    ocr_model = ARCHITECTURES["m3"][0]
    charset_path = tmp_path / ocr_model.filename
    charset_path.write_bytes(b"fake-ocr-onnx")
    charset_path.with_suffix(".meta.json").write_text(json.dumps({
        "module": ocr_model.runtime_module,
        "arch": ocr_model.arch,
        "input_hw": list(ocr_model.input_hw),
        "charset": "0123456789ABCDEFGHKLMNPRSTUVXYZ",
        "output_layout": "ctc_probs_NTC",
    }), encoding="utf-8")
    assert inspect_weight_file(charset_path).charset == "0123456789ABCDEFGHKLMNPRSTUVXYZ"

    listed = list_candidates_for_module(tmp_path, "m1", arch="yolo")
    assert listed[0].filename == "vehicle_yolo11n.onnx"
    assert listed[0].status == "ready"
    assert all(candidate.module == "m1_vehicle" for candidate in listed if candidate.exists and candidate.status == "ready")


@pytest.mark.parametrize(
    ("preset_id", "mode", "m1_arch", "m3_arch"),
    [
        ("yolo_ppocr", "traffic", "yolo", "ppocr"),
        ("dfine_ppocr", "traffic", "dfine", "ppocr"),
        ("yolo_lprnet", "traffic", "yolo", "lprnet"),
        ("dfine_lprnet", "traffic", "dfine", "lprnet"),
        ("security_face", "security", "yolo", "ppocr"),
    ],
)
def test_presets_build_runtime_config_with_expected_models_and_thresholds(
    tmp_path, preset_id, mode, m1_arch, m3_arch,
):
    paths = _write_required_weights(tmp_path)
    selection = selection_from_preset(
        preset_id, weights_dir=tmp_path,
        base_config_path=Path("configs/config.yaml"),
        plate_rules_path=Path("configs/plate_rules.yaml"),
        m1_conf=0.31, m2_conf=0.52, m4_conf=0.63,
        max_plate_batch=6, view_mode="rear", provider="cpu",
    )
    built = build_runtime_config(selection)
    cfg = built.inference

    assert PRESETS[preset_id].mode == mode
    assert cfg["app"]["mode"] == mode
    assert cfg["m1"]["arch"] == m1_arch
    assert cfg["m3"]["arch"] == m3_arch
    assert cfg["m1"]["score_floor"] == pytest.approx(0.31)
    assert cfg["m2"]["score_thresh"] == pytest.approx(0.52)
    assert cfg["m4"]["score_thresh"] == pytest.approx(0.63)
    assert cfg["runtime"]["provider"] == "cpu"
    assert cfg["camera"]["view_mode"] == "rear"
    assert cfg["dispatcher"]["max_plate_batch"] == 6
    if mode == "traffic":
        assert Path(cfg["m1"]["model_path"]) == paths[f"m1:{m1_arch}"]
        assert Path(cfg["m2"]["model_path"]) == paths["m2:yolo"]
        assert Path(cfg["m3"]["model_path"]) == paths[f"m3:{m3_arch}"]
    else:
        assert Path(cfg["m4"]["model_path"]) == paths["m4:yolo"]


def test_selection_validation_obeys_required_models_and_arch_metadata(tmp_path):
    selection = DemoSelectionConfig(weights_dir=tmp_path)
    with pytest.raises(ValueError, match="Thiếu trọng số ONNX.*M1"):
        validate_selection(selection)

    paths = _write_required_weights(tmp_path, modules={"m1", "m2", "m3"})
    selection.m1_model_path = paths["m1:yolo"]
    selection.m2_model_path = paths["m2:yolo"]
    selection.m3_model_path = paths["m3:ppocr"]
    assert set(validate_selection(selection)) == {"m1", "m2", "m3"}

    security_dir = tmp_path / "security"
    face = _write_required_weights(security_dir, modules={"m4"})["m4:yolo"]
    security = DemoSelectionConfig(mode="security", weights_dir=security_dir, m4_model_path=face)
    assert validate_selection(security) == {"m4": face}

    conflict = _write_model(tmp_path, "m1_vehicle", "dfine", "conflict.onnx", (640, 640))
    selection.m1_model_path = conflict
    with pytest.raises(ValueError, match="mâu thuẫn với metadata"):
        validate_selection(selection)


def test_single_image_config_is_applied_without_mutating_source_yaml(tmp_path):
    paths = _write_required_weights(tmp_path)
    config_file = Path("configs/config.yaml").resolve()
    before = config_file.read_bytes()
    selection = DemoSelectionConfig(
        weights_dir=tmp_path,
        m1_model_path=paths["m1:yolo"],
        m2_model_path=paths["m2:yolo"],
        m3_model_path=paths["m3:ppocr"],
        single_image_mode=True,
        full_frame_capture=True,
    )
    cfg = build_runtime_config(selection).inference
    assert cfg["tracker"]["min_hits"] == 1
    assert cfg["voting"]["lock_min_votes"] == 1
    assert cfg["camera"]["capture_polygon"] == [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
    assert config_file.read_bytes() == before


def _traffic_result():
    from edge_alpr.types import FrameResult, TrackResult

    track = TrackResult(
        track_id=7,
        in_zone=True,
        vehicle_box_xyxy=np.asarray([-5, 4, 35, 29], dtype=np.float32),
        is_coasting=False,
        time_since_update_sec=0.0,
        vehicle_class="car",
        class_conf=0.93,
        plate_text="30K12345",
        plate_display="30K-123.45",
        is_locked=True,
        votes=3,
        vote_score=2.4,
        plate_layout="plate_1line",
        plate_box_xyxy=np.asarray([10, 17, 31, 25], dtype=np.float32),
        plate_box_is_estimated=False,
        plate_expected=True,
    )
    return FrameResult(
        frame_idx=4, timestamp_sec=0.5, tracks=[track],
        timing_ms={"m1": 1.2, "tracker": 0.3, "total": 2.0},
        mode="traffic", fps=30.0,
    )


def test_demo_engine_traffic_outputs_records_safe_crops_and_serializable_json(tmp_path):
    paths = _write_required_weights(tmp_path)
    shutdown_calls = []
    factory_calls = []

    class PipelineStub:
        cfg = {"privacy": {"blur_faces": True, "blur_plates": False}}

        def process_image(self, image):
            return _traffic_result()

        def process_frame(self, frame, timestamp_sec=None, *, sync=False):
            factory_calls.append((timestamp_sec, sync))
            return _traffic_result()

        def shutdown(self):
            shutdown_calls.append("shutdown")

    def factory(cfg, rules, *, weights_dir, enable_worker):
        factory_calls.append((cfg["app"]["mode"], enable_worker, weights_dir))
        return PipelineStub()

    selection = DemoSelectionConfig(
        weights_dir=tmp_path,
        m1_model_path=paths["m1:yolo"], m2_model_path=paths["m2:yolo"],
        m3_model_path=paths["m3:ppocr"],
        single_image_mode=True,
    )
    engine = DemoEngine()
    load_info = engine.load(selection, pipeline_factory=factory)
    assert load_info["enable_worker"] is False
    image = np.full((320, 640, 3), (20, 80, 180), dtype=np.uint8)
    output = engine.process_image(image)
    vehicle = output.vehicles[0]
    assert isinstance(vehicle, DemoVehicleRecord)
    assert (vehicle.vehicle_class, vehicle.class_conf) == ("car", 0.93)
    assert vehicle.plate_display == "30K-123.45"
    assert vehicle.is_locked and vehicle.votes == 3 and vehicle.vote_score == pytest.approx(2.4)
    assert vehicle.vehicle_crop_bgr.shape[:2] == (25, 35)
    assert vehicle.plate_crop_bgr.shape[:2] == (8, 21)
    assert output.summary_counts == {"total_vehicles": 1, "locked_plates": 1, "vehicle_class:car": 1}
    assert output.annotated_bgr.shape == image.shape
    serialized = output.to_json_dict()
    assert "vehicle_crop_bgr" not in serialized["vehicles"][0]
    json.dumps(serialized)

    engine.set_privacy(blur_plates=True, blur_faces=False)
    frame_output = engine.process_frame(image, 1.25, sync=True)
    assert factory_calls[-1] == (1.25, True)
    assert frame_output.blur_plates_active is True
    assert engine.runtime_config["privacy"]["blur_plates"] is True
    engine.load(selection, pipeline_factory=factory)
    assert shutdown_calls == ["shutdown"]
    engine.close()
    engine.close()
    assert shutdown_calls == ["shutdown", "shutdown"]


def test_demo_engine_security_respects_capture_setting_and_closes_on_reload(tmp_path):
    from edge_alpr.types import FrameResult, SecurityFaceBox

    face_path = _write_required_weights(tmp_path, modules={"m4"})["m4:yolo"]
    shutdown_calls = []
    instances = []

    class SecurityPipelineStub:
        def __init__(self):
            self.cfg = {"privacy": {"blur_faces": True, "blur_plates": False}}
            instances.append(self)

        def process_frame(self, frame, timestamp_sec=None):
            return FrameResult(
                frame_idx=1, timestamp_sec=float(timestamp_sec or 0), tracks=[],
                timing_ms={"m4": 1.0, "total": 1.0}, mode="security", fps=25.0,
                security_faces=[SecurityFaceBox(
                    face_id=2, face_box_xyxy=np.asarray([20, 30, 120, 150]),
                    conf=0.91, is_estimated=True,
                )],
            )

        def shutdown(self):
            shutdown_calls.append(self)

    def factory(cfg, rules, *, weights_dir):
        return SecurityPipelineStub()

    selection = DemoSelectionConfig(
        mode="security", weights_dir=tmp_path, m4_model_path=face_path,
        capture_faces=False,
    )
    engine = DemoEngine()
    engine.load(selection, pipeline_factory=factory)
    output = engine.process_frame(np.full((240, 320, 3), 80, dtype=np.uint8), 0.25)
    assert len(output.faces) == 1
    face = output.faces[0]
    assert isinstance(face, DemoFaceRecord)
    assert (face.face_id, face.conf, face.is_estimated) == (2, 0.91, True)
    assert face.face_box_xyxy == (20.0, 30.0, 120.0, 150.0)
    assert face.face_crop_bgr is None
    assert output.summary_counts == {"total_faces": 1, "matched_faces": 0}
    json.dumps(output.to_json_dict())
    assert "face_crop_bgr" not in output.to_json_dict()["faces"][0]

    engine.load(selection, pipeline_factory=factory)
    assert shutdown_calls == [instances[0]]
    engine.close()
    assert shutdown_calls == instances

    with DemoEngine() as context_engine:
        context_engine.load(selection, pipeline_factory=factory)
    assert shutdown_calls == instances

