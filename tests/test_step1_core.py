"""Fast unit tests for BTL Step 1 contracts, preprocessing, zones and ONNX runtime."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from edge_alpr.backend import (
    OnnxBackend,
    from_relative_box,
    letterbox_image,
    to_relative_box,
    unletterbox_boxes,
)
from edge_alpr.config import ConfigError, load_config
from edge_alpr.exceptions import ContractMismatchError
from edge_alpr.types import Detection, LetterboxInfo, PlateObservation, RoiJob, VEHICLE_CLASSES
from edge_alpr.zones import (
    extract_vehicle_roi,
    filter_vehicle_geometry,
    is_in_capture_zone,
    is_in_ignore_zones,
    point_in_polygon,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "config.yaml"
RULES = ROOT / "configs" / "plate_rules.yaml"


def _read_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_yaml_config_and_plate_rules_validate(tmp_path: Path) -> None:
    loaded = load_config(CONFIG, RULES)
    assert loaded.inference["camera"]["view_mode"] == "both"
    assert loaded.inference["runtime"]["provider"] == "auto"
    assert loaded.inference["m1"]["classes"] == list(VEHICLE_CLASSES)
    assert len(loaded.plate_rules["province_codes"]) >= 60

    cfg = _read_yaml(CONFIG)
    cfg["camera"]["view_mode"] = "side"
    bad_config = tmp_path / "config.yaml"
    bad_config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ConfigError, match="view_mode"):
        load_config(bad_config, RULES)

    cfg = _read_yaml(CONFIG)
    cfg["camera"]["capture_polygon"] = [[0.0, 0.0], [1.0, 1.0]]
    bad_config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ConfigError, match="3 đỉnh"):
        load_config(bad_config, RULES)

    rules = _read_yaml(RULES)
    rules["province_codes"].remove("80")
    bad_rules = tmp_path / "plate_rules.yaml"
    bad_rules.write_text(yaml.safe_dump(rules), encoding="utf-8")
    with pytest.raises(ConfigError, match="80"):
        load_config(CONFIG, bad_rules)


def test_yaml_config_rejects_wrong_class_count_charset_and_ignore_polygon(tmp_path: Path) -> None:
    cfg = _read_yaml(CONFIG)
    cfg["m1"]["classes"].pop()
    bad_config = tmp_path / "config.yaml"
    bad_config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ConfigError, match="m1.classes"):
        load_config(bad_config, RULES)

    cfg = _read_yaml(CONFIG)
    cfg["m3"]["charset"] = "I" + cfg["m3"]["charset"][1:]
    bad_config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ConfigError, match="charset"):
        load_config(bad_config, RULES)

    cfg = _read_yaml(CONFIG)
    cfg["camera"]["ignore_polygons"] = [[[0.1, 0.1], [0.9, 0.9]]]
    bad_config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ConfigError, match="ignore_polygons"):
        load_config(bad_config, RULES)


def test_step1_types_preserve_legacy_constructor_compatibility() -> None:
    lb = LetterboxInfo(1.0, 0.0, 0.0, orig_hw=(10, 20), target_hw=(10, 20))
    assert lb.orig_hw == lb.src_hw == (10, 20)
    detection = Detection(np.asarray([1, 2, 8, 9]), 0.9, 1)
    np.testing.assert_allclose(detection.box_xyxy, [1, 2, 8, 9])
    assert detection.y2_raw == 9.0

    roi = np.zeros((4, 4, 3), dtype=np.uint8)
    job = RoiJob(
        1, 0.5, 0.8, tasks={"plate"}, roi_bgr=roi, roi_origin=(3, 4),
        vehicle_box_xyxy=detection.box_xyxy, vehicle_class="car",
        vehicle_y2_raw=detection.y2_raw,
    )
    assert job.tasks == {"plate"}
    assert job.vehicle_class == "car"
    plate = PlateObservation(clean_text="30A12345", raw_text="30A12345")
    assert plate.clean == plate.clean_text == "30A12345"
    assert issubclass(ConfigError, ValueError)
    assert issubclass(ContractMismatchError, RuntimeError)


@pytest.mark.parametrize("image_hw", [(1080, 1920), (1200, 1600)])
def test_letterbox_round_trip_is_subpixel(image_hw: tuple[int, int]) -> None:
    height, width = image_hw
    image = np.zeros((height, width, 3), dtype=np.uint8)
    _, info = letterbox_image(image, (384, 640))
    boxes = np.asarray([[width * 0.13, height * 0.17, width * 0.81, height * 0.88]], dtype=np.float32)
    model_boxes = boxes.copy()
    model_boxes[:, (0, 2)] = model_boxes[:, (0, 2)] * info.scale + info.pad_x
    model_boxes[:, (1, 3)] = model_boxes[:, (1, 3)] * info.scale + info.pad_y
    restored = unletterbox_boxes(model_boxes, info)
    assert np.max(np.abs(restored - boxes)) < 1.0


def test_relative_boxes_keep_out_of_range_values_until_projection() -> None:
    vehicle = np.asarray([0.0, 0.0, 100.0, 100.0], dtype=np.float32)
    plate = np.asarray([-5.0, 20.0, 110.0, 70.0], dtype=np.float32)
    relative = to_relative_box(plate, vehicle)
    assert relative[0] < 0.0
    assert relative[2] > 1.0
    projected = from_relative_box(relative, vehicle, (60, 80))
    np.testing.assert_allclose(projected, [0.0, 20.0, 80.0, 60.0])


def test_concave_zone_and_zone_reference_points() -> None:
    l_shape = [[0.0, 0.0], [0.75, 0.0], [0.75, 0.25], [0.25, 0.25], [0.25, 0.75], [0.0, 0.75]]
    assert point_in_polygon((10.0, 10.0), l_shape, (100, 100))
    assert not point_in_polygon((60.0, 60.0), l_shape, (100, 100))

    capture = [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]
    assert is_in_capture_zone(np.asarray([40.0, 40.0, 60.0, 80.0]), capture, (100, 100))
    assert not is_in_capture_zone(np.asarray([0.0, 40.0, 10.0, 80.0]), capture, (100, 100))

    ignore = [[[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]]
    assert is_in_ignore_zones(np.asarray([40.0, 40.0, 60.0, 60.0]), ignore, (100, 100))
    assert not is_in_ignore_zones(np.asarray([0.0, 0.0, 10.0, 10.0]), ignore, (100, 100))


def test_vehicle_geometry_filters_small_large_and_class_aspect() -> None:
    boxes = np.asarray(
        [
            [0.0, 0.0, 1.0, 20.0],      # too narrow
            [0.0, 0.0, 90.0, 90.0],     # area ratio > 0.80
            [10.0, 10.0, 20.0, 34.0],  # motorcycle h/w=2.4: keep
            [30.0, 10.0, 40.0, 30.0],  # car h/w=2.0: reject
        ],
        dtype=np.float32,
    )
    scores = np.asarray([0.1, 0.2, 0.9, 0.8], dtype=np.float32)
    classes = np.asarray([0, 0, 1, 0], dtype=np.int64)
    guard = {
        "min_w_ratio": 0.028,
        "min_h_ratio": 0.05,
        "max_area_ratio": 0.80,
        "max_aspect_hw": {"motorcycle": 2.6, "car": 1.6, "truck": 1.6, "bus": 1.6, "default": 1.6},
    }
    filtered_boxes, filtered_scores, filtered_classes = filter_vehicle_geometry(
        boxes, scores, classes, (100, 100), guard
    )
    np.testing.assert_allclose(filtered_boxes, [boxes[2]])
    np.testing.assert_allclose(filtered_scores, [0.9])
    np.testing.assert_array_equal(filtered_classes, [1])


def test_original_frame_roi_at_image_edge() -> None:
    frame = np.zeros((32, 48, 3), dtype=np.uint8)
    roi, origin = extract_vehicle_roi(frame, np.asarray([-4.0, -3.0, 12.0, 14.0]), 0.08)
    assert origin == (0, 0)
    assert roi.ndim == 3 and roi.shape[2] == 3 and roi.size > 0
    assert roi.dtype == np.uint8



def _make_identity_onnx(tmp_path: Path) -> tuple[Path, Path]:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    model_path = tmp_path / "identity.onnx"
    meta_path = tmp_path / "identity.meta.json"
    image_input = helper.make_tensor_value_info("images", TensorProto.FLOAT, ["batch", 3, 8, 8])
    image_output = helper.make_tensor_value_info("features", TensorProto.FLOAT, ["batch", 3, 8, 8])
    graph = helper.make_graph(
        [helper.make_node("Identity", ["images"], ["features"])],
        "identity_test",
        [image_input],
        [image_output],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 13)],
        producer_name="edge-alpr-step1-test",
    )
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, model_path)
    meta_path.write_text(
        json.dumps(
            {
                "module": "test_identity",
                "input_hw": [8, 8],
                "class_names": ["identity"],
                "input": {"name": "images", "shape": ["batch", 3, 8, 8]},
                "output": {
                    "name": "features",
                    "shape": ["batch", 3, 8, 8],
                    "layout": "identity",
                },
            }
        ),
        encoding="utf-8",
    )
    return model_path, meta_path


def test_cuda_dll_registration_keeps_handles_and_preloads_once(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from edge_alpr import backend

    directories = [tmp_path / "nvidia" / package / "bin" for package in ("cublas", "cudnn")]
    directories.append(tmp_path / "torch" / "lib")
    for directory in directories:
        directory.mkdir(parents=True)
    loaded, registered = [], {}

    def add(directory):
        handle = object()
        registered[Path(directory)] = handle
        return handle

    monkeypatch.setattr(backend, "os", SimpleNamespace(name="nt", add_dll_directory=add))
    monkeypatch.setattr(backend.sysconfig, "get_path", lambda _: str(tmp_path))
    monkeypatch.setattr(backend, "_DLL_HANDLES", {})
    monkeypatch.setattr(backend, "_CUDA_PRELOADED", False)
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(preload_dlls=lambda directory: loaded.append(directory)))
    backend.register_cuda_dll_directories()
    backend.register_cuda_dll_directories()
    assert set(registered) == set(directories)
    assert backend._DLL_HANDLES == registered and loaded == [""]


def test_onnx_backend_dynamic_batches_and_contract_mismatch(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")
    model_path, meta_path = _make_identity_onnx(tmp_path)
    backend = OnnxBackend(
        model_path,
        meta_path,
        expected_module="test_identity",
        expected_input_hw=(8, 8),
        expected_classes=["identity"],
        provider="cpu",
    )
    backend.warmup(1)
    for batch_size in (1, 2):
        batch = np.full((batch_size, 3, 8, 8), 0.25, dtype=np.float32)
        np.testing.assert_allclose(backend.run(batch), batch)

    with pytest.raises(ContractMismatchError, match="class_names"):
        OnnxBackend(model_path, meta_path, expected_classes=["car"], provider="cpu")
    with pytest.raises(ContractMismatchError, match="input_hw"):
        OnnxBackend(model_path, meta_path, expected_input_hw=(16, 16), provider="cpu")
