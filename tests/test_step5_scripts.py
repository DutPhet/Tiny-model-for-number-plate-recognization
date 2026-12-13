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

from scripts.data import prepare_m1_data, prepare_m3_data
from scripts.eval import draw_zone, verify_onnx_contracts
from scripts.export import export_onnx
from scripts.train import train_yolo

prepare_datasets = prepare_m1_data


def test_yolo_run_artifacts_are_normalized_and_metrics_are_parsed(tmp_path):
    (tmp_path / "args.yaml").write_text("epochs: 2\nimgsz: 640\n", encoding="utf-8")
    (tmp_path / "results.csv").write_text(
        " epoch, train/box_loss, metrics/mAP50(B)\n1,1.25,0.4\n2,0.75,0.6\n",
        encoding="utf-8",
    )
    (tmp_path / "preview.jpg").write_bytes(b"preview")
    (tmp_path / "preview.png").write_bytes(b"preview")
    train_yolo._normalize_yolo_run_artifacts(tmp_path, "m1")
    assert (tmp_path / "config.yaml").is_file()
    assert not (tmp_path / "args.yaml").exists()
    assert not (tmp_path / "preview.jpg").exists()
    assert not (tmp_path / "preview.png").exists()
    metrics = json.loads((tmp_path / "train_metrics.json").read_text(encoding="utf-8"))
    assert metrics["history"][1]["epoch"] == 2
    assert metrics["history"][1]["metrics/mAP50(B)"] == pytest.approx(0.6)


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
    report = prepare_m3_data.prepare_ocr_dataset(
        labels, output, rules_path=ROOT / "configs" / "plate_rules.yaml", val_ratio=0.2
    )
    assert report["accepted"] == 1 and report["rejected"] == 4
    prepared_rows = (output / "train.txt").read_text(encoding="utf-8") + (output / "val.txt").read_text(encoding="utf-8")
    assert "30K12345" in prepared_rows
    assert all(f"30{char}12345" not in prepared_rows for char in "IOQW")
    assert len((output / "rejected.tsv").read_text(encoding="utf-8").splitlines()) == 4

def test_train_yolo_passes_freeze_to_trainer(monkeypatch, tmp_path):
    import types

    received = []
    class Stub:
        def __init__(self, *args, **kwargs):
            pass

        def add_callback(self, *args):
            pass

        def train(self, **kwargs):
            received.append(kwargs["freeze"])

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=Stub))
    monkeypatch.setattr(train_yolo, "validate_dataset", lambda *_: {"root": "m1_dataset_gemini"})
    for index, extra in enumerate(([], ["--freeze", "10"])):
        output_dir = tmp_path / f"run-{index}"
        assert train_yolo.main([
            "--data", "sample.yaml", "--device", "cpu", "--output-dir", str(output_dir), *extra,
        ]) == 0
    assert received == [None, 10]


def test_train_yolo_dry_run_uses_v51_task_contracts(capsys, monkeypatch, tmp_path):
    class YoloStub:
        def __init__(self, *_args, **_kwargs):
            pass

    ultralytics = ModuleType("ultralytics")
    ultralytics.YOLO = YoloStub
    monkeypatch.setitem(sys.modules, "ultralytics", ultralytics)

    contracts = {
        "m1": (["car", "motorcycle", "truck", "bus"], 640, True, ["--rect"]),
        "m2": (["plate_1line", "plate_2line"], 384, False, []),
    }
    for task, (names, imgsz, rect, extra) in contracts.items():
        root = tmp_path / task
        (root / "train").mkdir(parents=True)
        (root / "val").mkdir()
        data_yaml = root / "data.yaml"
        data_yaml.write_text(yaml.safe_dump({
            "path": str(root), "train": "train", "val": "val",
            "nc": len(names), "names": names,
        }), encoding="utf-8")
        assert train_yolo.main(["--task", task, "--data", str(data_yaml), "--dry-run", *extra]) == 0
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


def test_step5_contract_specs_cover_three_modules_and_comparison_models():
    expected = {
        "m1": ((384, 640), 1),
        "m2": ((384, 384), 2),
        "m3": ((48, 224), 2),
    }
    assert {spec.key: (spec.input_hw, spec.batch) for spec in verify_onnx_contracts.MODEL_SPECS} == expected
    assert {spec.key for spec in verify_onnx_contracts.specs_for_mode("traffic")} == {"m1", "m2", "m3"}
    assert {spec.key for spec in verify_onnx_contracts.specs_for_mode("traffic_fullframe")} == {"m2", "m3"}
    assert len(verify_onnx_contracts.specs_for_mode("all")) == 3


def test_export_shape_contracts_accept_supported_symbolic_axes():
    export_onnx._validate_graph_shapes(
        "m2", ["batch", 3, "height", "width"], ["batch", 6, "anchors"], batch_size=2
    )
    export_onnx._validate_graph_shapes(
        "m1", [1, 3, 384, 640], [1, 8, 5040], batch_size=1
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
            "m1", ["batch", 3, 384, 640], ["batch", 8, 5040], batch_size=2
        )
    with pytest.raises(ValueError, match="input W"):
        export_onnx._validate_graph_shapes(
            "m3", [2, 3, 48, 223], [2, 21, 32], batch_size=2
        )


def test_prepare_yolo_contracts_cover_v51_vehicle_and_plate_classes(tmp_path):
    assert prepare_datasets.YOLO_CLASSES["m1"] == ("car", "motorcycle", "truck", "bus")

    for task, class_id in (("m1", 3), ("m2", 0)):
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
