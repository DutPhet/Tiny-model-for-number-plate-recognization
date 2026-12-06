from __future__ import annotations

import ast
import json
from pathlib import Path
import shutil
import sys
from types import ModuleType

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from scripts import draw_zone, export_onnx, prepare_datasets, train_yolo, verify_onnx_contracts


def test_draw_zone_points_mode_updates_capture_and_rejects_short_polygon(tmp_path):
    config = tmp_path / "config.yaml"
    shutil.copy2(ROOT / "configs" / "config.yaml", config)
    points = "0.10,0.45 0.90,0.45 0.95,0.95 0.05,0.95"
    assert draw_zone.main([
        "--config", str(config), "--mode", "capture", "--points", points, "--no-gui"
    ]) == 0
    value = yaml.safe_load(config.read_text(encoding="utf-8"))
    assert value["camera"]["capture_polygon"] == [
        [0.1, 0.45], [0.9, 0.45], [0.95, 0.95], [0.05, 0.95]
    ]
    assert draw_zone.main([
        "--config", str(config), "--mode", "capture", "--points", "0.1,0.2 0.8,0.2", "--no-gui"
    ]) == 2


def test_draw_zone_monitor_points_mode_updates_security_polygon(tmp_path):
    config = tmp_path / "config.yaml"
    shutil.copy2(ROOT / "configs" / "config.yaml", config)
    original = yaml.safe_load(config.read_text(encoding="utf-8"))
    points = "0.15,0.20 0.85,0.20 0.90,0.90 0.10,0.90"
    assert draw_zone.main([
        "--config", str(config), "--mode", "monitor", "--points", points, "--no-gui"
    ]) == 0
    value = yaml.safe_load(config.read_text(encoding="utf-8"))
    assert value["security"]["monitor_polygon"] == [
        [0.15, 0.2], [0.85, 0.2], [0.9, 0.9], [0.1, 0.9]
    ]
    assert value["camera"]["capture_polygon"] == original["camera"]["capture_polygon"]


def test_prepare_yolo_detects_invalid_class_id(tmp_path):
    root = tmp_path / "dataset"
    for split in ("train", "val"):
        image_dir = root / "images" / split
        label_dir = root / "labels" / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        (image_dir / "sample.jpg").write_bytes(b"image")
        (label_dir / "sample.txt").write_text("6 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    report = prepare_datasets.check_yolo_dataset(root, "m1")
    assert not report["ok"]
    assert any("class_id=6" in error for error in report["errors"])

    (root / "labels" / "train" / "sample.txt").write_text("inf 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    report = prepare_datasets.check_yolo_dataset(root, "m1")
    assert not report["ok"]
    assert any("số nguyên hữu hạn" in error for error in report["errors"])

    (root / "labels" / "train" / "sample.txt").write_text("0 0.5 0.5 0 0.2\n", encoding="utf-8")
    report = prepare_datasets.check_yolo_dataset(root, "m1")
    assert not report["ok"]
    assert any("chiều rộng và chiều cao" in error for error in report["errors"])


def test_prepare_ocr_filters_forbidden_characters(tmp_path):
    labels = tmp_path / "labels.tsv"
    labels.write_text(
        "cam_a/frame1.jpg\t30K12345\n"
        "cam_b/frame2.jpg\t30I12345\n"
        "cam_c/frame3.jpg\t30O12345\n"
        "cam_d/frame4.jpg\t30Q12345\n"
        "cam_e/frame5.jpg\t30W12345\n",
        encoding="utf-8",
    )
    output = tmp_path / "prepared"
    report = prepare_datasets.prepare_ocr_dataset(
        labels, output, rules_path=ROOT / "configs" / "plate_rules.yaml", val_ratio=0.2
    )
    assert report["accepted"] == 1 and report["rejected"] == 4
    prepared_rows = (output / "train.txt").read_text(encoding="utf-8") + (output / "val.txt").read_text(encoding="utf-8")
    assert "30K12345" in prepared_rows
    assert all(f"30{char}12345" not in prepared_rows for char in "IOQW")
    assert len((output / "rejected.tsv").read_text(encoding="utf-8").splitlines()) == 4

def test_train_yolo_dry_run_uses_v51_task_contracts(capsys, monkeypatch, tmp_path):
    class YoloStub:
        def __init__(self, *_args, **_kwargs):
            pass

    ultralytics = ModuleType("ultralytics")
    ultralytics.YOLO = YoloStub
    monkeypatch.setitem(sys.modules, "ultralytics", ultralytics)

    contracts = {
        "m1": (["car", "motorcycle", "truck", "bus"], 640, True),
        "m4": (["face"], 640, True),
        "m2": (["plate_1line", "plate_2line"], 384, False),
    }
    for task, (names, imgsz, rect) in contracts.items():
        root = tmp_path / task
        (root / "train").mkdir(parents=True)
        (root / "val").mkdir()
        data_yaml = root / "data.yaml"
        data_yaml.write_text(yaml.safe_dump({
            "path": str(root), "train": "train", "val": "val",
            "nc": len(names), "names": names,
        }), encoding="utf-8")
        assert train_yolo.main(["--task", task, "--data", str(data_yaml), "--dry-run"]) == 0
        result = json.loads(capsys.readouterr().out)
        assert result["imgsz"] == imgsz and result["rect"] is rect
        assert result["classes"] == names

def test_runtime_tree_has_no_training_or_export_imports():
    forbidden = {"torch", "ultralytics", "paddle", "paddlepaddle", "onnx", "matplotlib"}
    for path in (ROOT / "src" / "edge_alpr").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            modules: list[str] = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules = [node.module]
            for module in modules:
                assert module.split(".", 1)[0] not in forbidden, f"{path}: forbidden import {module}"


def test_step5_contract_specs_cover_four_modules_and_comparison_models():
    expected = {
        "m1": ((384, 640), 1),
        "m2": ((384, 384), 2),
        "m3": ((48, 224), 2),
        "m4": ((384, 640), 1),
    }
    assert {spec.key: (spec.input_hw, spec.batch) for spec in verify_onnx_contracts.MODEL_SPECS} == expected
    m4 = next(spec for spec in verify_onnx_contracts.MODEL_SPECS if spec.key == "m4")
    assert (m4.output_channels, m4.anchors, m4.classes) == (5, 5040, ("face",))
    assert {spec.key for spec in verify_onnx_contracts.specs_for_mode("traffic")} == {"m1", "m2", "m3"}
    assert {spec.key for spec in verify_onnx_contracts.specs_for_mode("security")} == {"m4"}
    assert len(verify_onnx_contracts.specs_for_mode("all")) == 4
    assert export_onnx._metadata_values("m4")["version"] == "5.1"


def test_export_shape_contracts_accept_supported_symbolic_axes():
    export_onnx._validate_graph_shapes(
        "m2", ["batch", 3, "height", "width"], ["batch", 6, "anchors"], batch_size=2
    )
    export_onnx._validate_graph_shapes(
        "m4", [1, 3, 384, 640], [1, 5, 5040], batch_size=1
    )
    export_onnx._validate_graph_shapes(
        "m3", ["batch", 3, 48, "width"], ["batch", "time", 32], batch_size=2
    )
    with pytest.raises(ValueError, match="input H"):
        export_onnx._validate_graph_shapes(
            "m1", [1, 3, "height", 640], [1, 8, 5040], batch_size=1
        )
    with pytest.raises(ValueError, match="batch tĩnh"):
        export_onnx._validate_graph_shapes(
            "m4", ["batch", 3, 384, 640], ["batch", 5, 5040], batch_size=2
        )
    with pytest.raises(ValueError, match="input W"):
        export_onnx._validate_graph_shapes(
            "m3", [2, 3, 48, 223], [2, 21, 32], batch_size=2
        )


def test_prepare_yolo_contracts_cover_v51_vehicle_and_full_frame_face_classes(tmp_path):
    assert prepare_datasets.YOLO_CLASSES["m1"] == ("car", "motorcycle", "truck", "bus")
    assert prepare_datasets.YOLO_CLASSES["m4"] == ("face",)
    assert prepare_datasets.YOLO_INPUT_HW["m4"] == (384, 640)
    assert prepare_datasets.YOLO_IMAGE_SCOPE["m4"] == "full_frame"

    for task, class_id in (("m1", 3), ("m4", 0)):
        root = tmp_path / task
        for split in ("train", "val"):
            image_dir = root / "images" / split
            label_dir = root / "labels" / split
            image_dir.mkdir(parents=True)
            label_dir.mkdir(parents=True)
            (image_dir / "frame.jpg").write_bytes(b"fixture")
            (label_dir / "frame.txt").write_text(
                f"{class_id} 0.5 0.5 0.2 0.2\n", encoding="utf-8"
            )
        report = prepare_datasets.check_yolo_dataset(root, task)
        assert report["ok"]
        assert report["class_names"] == list(prepare_datasets.YOLO_CLASSES[task])
        assert report["input_hw"] == list(prepare_datasets.YOLO_INPUT_HW[task])
        assert report["image_scope"] == prepare_datasets.YOLO_IMAGE_SCOPE[task]
