from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from demo.engine import DemoEngine, DemoVehicleRecord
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
from edge_alpr.types import PLATE_CHARSET, PLATE_LAYOUTS, VEHICLE_CLASSES


def _write_model(
    directory: Path,
    module: str,
    arch: str,
    filename: str,
    input_hw: tuple[int, int],
    *,
    include_arch: bool = True,
    class_names_override: list[str] | None = None,
) -> Path:
    path = directory / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"fake-onnx-data")
    canonical_module = {
        "m1": "m1_vehicle", "m2": "m2_plate", "m3": "m3_ocr",
    }.get(module, module)
    metadata = {
        "module": module,
        "input_hw": list(input_hw),
        "output_layout": (
            "ctc_probs_NTC" if canonical_module == "m3_ocr"
            else "dfine_logits_boxes" if arch == "dfine" else "yolo"
        ),
    }
    if class_names_override is not None:
        metadata["class_names"] = class_names_override
    elif canonical_module == "m1_vehicle":
        metadata["class_names"] = list(VEHICLE_CLASSES)
    elif canonical_module == "m2_plate":
        metadata["class_names"] = list(PLATE_LAYOUTS)
    elif canonical_module == "m3_ocr":
        metadata["charset"] = PLATE_CHARSET
    else:
        metadata["class_names"] = ["placeholder"]
    if include_arch:
        metadata["arch"] = arch
    path.with_suffix(".meta.json").write_text(json.dumps(metadata), encoding="utf-8")
    return path


def _write_required_weights(directory: Path, *, modules: set[str] | None = None) -> dict[str, Path]:
    requested = modules or {"m1", "m2", "m3"}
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
    assert candidates[ready.name].class_names == VEHICLE_CLASSES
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


def test_canonical_default_and_custom_selection_have_no_legacy_fallback(tmp_path, caplog):
    paths = _write_required_weights(tmp_path)
    alias = _write_model(tmp_path, "m1_vehicle", "yolo", "m1_gemini.onnx", (384, 640))
    selection = DemoSelectionConfig(weights_dir=tmp_path)
    assert selection.view_mode == "both"
    assert validate_selection(selection)["m1"] == paths["m1:yolo"]
    assert validate_selection(selection)["m3"] == paths["m3:ppocr"]
    candidates = list_candidates_for_module(tmp_path, "m1", "yolo")
    assert [c.path for c in candidates if c.is_default] == [paths["m1:yolo"]]
    selection.m1_model_path = alias
    assert validate_selection(selection)["m1"] == alias
    paths["m1:yolo"].unlink()
    selection.m1_model_path = None
    assert validate_selection(selection, check_files=False)["m1"] == tmp_path / "vehicle_yolo11n.onnx"
    assert not any(r.levelname == "WARNING" for r in caplog.records)


@pytest.mark.parametrize(
    ("preset_id", "mode", "m1_arch", "m3_arch"),
    [
        ("yolo_ppocr", "traffic", "yolo", "ppocr"),
        ("dfine_ppocr", "traffic", "dfine", "ppocr"),
        ("yolo_lprnet", "traffic", "yolo", "lprnet"),
        ("dfine_lprnet", "traffic", "dfine", "lprnet"),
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
        m1_conf=0.31, m2_conf=0.52,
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
    assert cfg["runtime"]["provider"] == "cpu"
    assert cfg["camera"]["view_mode"] == "rear"
    assert cfg["dispatcher"]["max_plate_batch"] == 6
    if m1_arch == "dfine":
        assert cfg["m1"]["track_floor"] == pytest.approx(0.22)
        assert cfg["m1"]["max_det"] == 40
        assert cfg["m1"]["class_agnostic_nms_iou"] == pytest.approx(0.65)
        assert cfg["m1"]["per_class_track_floor"] == {"truck": 0.50, "bus": 0.50}
        assert cfg["dispatcher"]["max_plate_batch"] == 6
        assert cfg["m1"]["per_class_high_thresh"] == {
            "car": pytest.approx(0.34),
            "motorcycle": pytest.approx(0.31),
            "truck": pytest.approx(0.70),
            "bus": pytest.approx(0.70),
        }
    else:
        assert "track_floor" not in cfg["m1"]
        assert "per_class_high_thresh" not in cfg["m1"]
        assert "per_class_track_floor" not in cfg["m1"]
        assert "class_agnostic_nms_iou" not in cfg["m1"]
    assert Path(cfg["m1"]["model_path"]) == paths[f"m1:{m1_arch}"]
    assert Path(cfg["m2"]["model_path"]) == paths["m2:yolo"]
    assert Path(cfg["m3"]["model_path"]) == paths[f"m3:{m3_arch}"]


def test_selection_validation_obeys_required_models_and_arch_metadata(tmp_path):
    selection = DemoSelectionConfig(weights_dir=tmp_path)
    with pytest.raises(ValueError, match="Thiếu trọng số ONNX.*M1"):
        validate_selection(selection)

    paths = _write_required_weights(tmp_path, modules={"m1", "m2", "m3"})
    selection.m1_model_path = paths["m1:yolo"]
    selection.m2_model_path = paths["m2:yolo"]
    selection.m3_model_path = paths["m3:ppocr"]
    assert set(validate_selection(selection)) == {"m1", "m2", "m3"}


    conflict = _write_model(tmp_path, "m1_vehicle", "dfine", "conflict.onnx", (640, 640))
    selection.m1_model_path = conflict
    with pytest.raises(ValueError, match="mâu thuẫn với metadata"):
        validate_selection(selection)


def test_dfine_comparison_preset_caps_reader_batch_without_changing_yolo(tmp_path):
    _write_required_weights(tmp_path)
    dfine = build_runtime_config(
        selection_from_preset(
            "dfine_ppocr", weights_dir=tmp_path,
            base_config_path=Path("configs/config.yaml"),
            plate_rules_path=Path("configs/plate_rules.yaml"),
            provider="cpu",
        )
    )
    yolo = build_runtime_config(
        selection_from_preset(
            "yolo_ppocr", weights_dir=tmp_path,
            base_config_path=Path("configs/config.yaml"),
            plate_rules_path=Path("configs/plate_rules.yaml"),
            provider="cpu",
        )
    )

    assert dfine.inference["dispatcher"]["max_plate_batch"] == 4
    assert yolo.inference["dispatcher"]["max_plate_batch"] is None
    assert yolo.inference["tracker"]["low_thresh"] == pytest.approx(0.08)
    assert yolo.inference["m1"]["score_floor"] == pytest.approx(0.35)

    switched = build_runtime_config(
        selection_from_preset(
            "dfine_ppocr", weights_dir=tmp_path, m1_arch="yolo",
            base_config_path=Path("configs/config.yaml"),
            plate_rules_path=Path("configs/plate_rules.yaml"),
            provider="cpu",
        )
    )
    assert "track_floor" not in switched.inference["m1"]
    assert switched.inference["dispatcher"]["max_plate_batch"] is None
    assert switched.inference["tracker"]["low_thresh"] == pytest.approx(0.08)


def test_dfine_thresholds_follow_m1_conf_slider_for_all_dfine_presets(tmp_path):
    _write_required_weights(tmp_path)
    for preset_id in ("dfine_ppocr", "dfine_lprnet"):
        selection = selection_from_preset(
            preset_id, weights_dir=tmp_path, m1_conf=0.12,
            base_config_path=Path("configs/config.yaml"),
            plate_rules_path=Path("configs/plate_rules.yaml"),
            provider="cpu",
        )
        cfg = build_runtime_config(selection).inference
        assert cfg["m1"]["per_class_high_thresh"] == {
            "car": pytest.approx(0.15), "motorcycle": pytest.approx(0.12),
            "truck": pytest.approx(0.70), "bus": pytest.approx(0.70),
        }


def test_registry_rejects_legacy_six_class_m1_metadata(tmp_path):
    paths = _write_required_weights(tmp_path, modules={"m1", "m2", "m3"})
    m1_path = paths["m1:yolo"]
    _write_model(
        tmp_path,
        "m1_vehicle",
        "yolo",
        m1_path.name,
        (384, 640),
        class_names_override=["bicycle", "motorcycle", "car", "van_pickup", "truck", "bus"],
    )
    candidate = inspect_weight_file(m1_path)
    assert candidate.status == "invalid_meta"
    assert "M1 class_names" in (candidate.warning or "")

    selection = DemoSelectionConfig(
        weights_dir=tmp_path,
        m1_model_path=m1_path,
        m2_model_path=paths["m2:yolo"],
        m3_model_path=paths["m3:ppocr"],
    )
    with pytest.raises(ValueError, match="Metadata không hợp lệ.*M1 class_names"):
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
        cfg = {"privacy": {"blur_plates": False}}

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

    engine.set_privacy(blur_plates=True)
    frame_output = engine.process_frame(image, 1.25, sync=True)
    assert factory_calls[-1] == (1.25, True)
    assert frame_output.blur_plates_active is True
    assert engine.runtime_config["privacy"]["blur_plates"] is True
    engine.load(selection, pipeline_factory=factory)
    assert shutdown_calls == ["shutdown"]
    engine.close()
    engine.close()
    assert shutdown_calls == ["shutdown", "shutdown"]
