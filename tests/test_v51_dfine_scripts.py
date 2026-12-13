from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
torch = pytest.importorskip("torch")
from torch import nn
from torch.utils.data import DataLoader

from edge_alpr.backend import letterbox_image
from edge_alpr.config import load_config
from edge_alpr.detect import vehicle as vehicle_module
from edge_alpr.detect.vehicle import VehicleDetector
from edge_alpr.exceptions import ContractMismatchError
from edge_alpr.pipeline import TrafficPipeline
from edge_alpr.types import LetterboxInfo, VEHICLE_CLASSES
from scripts.train import dfine_utils, train_dfine
from scripts.export import export_dfine_onnx


ROOT = Path(__file__).resolve().parents[1]


def test_dfine_checkpoint_ranking_with_legacy_history():
    better = train_dfine._is_better_checkpoint
    best = (0.70, 0.48, 3.0)
    assert better(0.71, 0.40, 3.5, *best)
    assert better(0.70, 0.49, 3.5, *best)
    assert not better(0.70, 0.47, 2.0, *best)
    assert better(0.70, 0.48, 2.0, *best)
    assert not better(*best, *best)
    assert better(0.70, -1.0, 2.0, 0.70, -1.0, 3.0)


def _write_dataset(root: Path, *, names=None) -> Path:
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        image = np.full((80, 160, 3), 90, dtype=np.uint8)
        cv2.rectangle(image, (35, 20), (120, 65), (220, 220, 220), -1)
        assert cv2.imwrite(str(root / "images" / split / "sample.png"), image)
        (root / "labels" / split / "sample.txt").write_text("2 0.5 0.5 0.5 0.5\n", encoding="utf-8")
    mapping = names or {index: name for index, name in enumerate(VEHICLE_CLASSES)}
    data_yaml = root / "data.yaml"
    data_yaml.write_text(
        "path: " + json.dumps(str(root)) + "\n"
        + "train: images/train\nval: images/val\n"
        + f"nc: {len(VEHICLE_CLASSES)}\n"
        + "names:\n"
        + "".join(f"  {index}: {json.dumps(name)}\n" for index, name in (mapping.items() if isinstance(mapping, dict) else enumerate(mapping))),
        encoding="utf-8",
    )
    return data_yaml


def _dfine_detector_cfg():
    return {
        "m1": {"arch": "dfine", "input_hw": [640, 640], "score_floor": 0.25, "max_det": 60},
        "camera": {"ignore_polygons": []},
        "guard": {
            "min_w_ratio": 0.022, "min_h_ratio": 0.045, "max_area_ratio": 0.80,
            "max_aspect_hw": {"motorcycle": 2.6, "default": 1.6},
        },
    }


def _dfine_backend_stub():
    meta = SimpleNamespace(
        module="m1_vehicle", arch="dfine", input_hw=(640, 640),
        class_names=VEHICLE_CLASSES, preprocess={}, postprocess={"use_nms": False},
        outputs=[{"name": "logits", "role": "logits"}, {"name": "boxes", "role": "boxes"}],
    )
    return SimpleNamespace(meta=meta)


def test_dfine_shared_letterbox_maps_yolo_targets_into_runtime_canvas():
    frame = np.zeros((320, 640, 3), dtype=np.uint8)
    class_ids = np.asarray([2], dtype=np.int64)
    yolo_boxes = np.asarray([[0.5, 0.5, 0.5, 0.5]], dtype=np.float32)
    tensor, classes, boxes = dfine_utils.prepare_dfine_image_and_targets(frame, class_ids, yolo_boxes)
    runtime_tensor, _ = letterbox_image(frame, (640, 640), 114)
    assert tensor.shape == (3, 640, 640)
    np.testing.assert_array_equal(tensor, runtime_tensor)
    np.testing.assert_array_equal(classes, class_ids)
    np.testing.assert_allclose(boxes, [[0.5, 0.5, 0.5, 0.25]], atol=1e-6)


def test_dfine_fast_letterbox_preprocess_matches_contract_tensor():
    detector = VehicleDetector(_dfine_detector_cfg(), backend=_dfine_backend_stub())
    frame = np.random.default_rng(5).integers(0, 256, (1440, 2560, 3), dtype=np.uint8)

    optimized, optimized_info = detector._preprocess_dfine(frame)
    reference, reference_info = letterbox_image(frame, (640, 640), 114)

    np.testing.assert_allclose(optimized, reference[None, ...], rtol=0.0, atol=6e-8)
    assert optimized_info == reference_info


def test_dfine_data_yaml_uses_four_fixed_vehicle_classes(tmp_path):
    data_yaml = _write_dataset(tmp_path)
    root, names = dfine_utils.read_data_yaml(data_yaml)
    assert root == tmp_path.resolve()
    assert names == VEHICLE_CLASSES
    records = dfine_utils.read_yolo_split(data_yaml, "train")
    assert len(records) == 1
    classes, boxes = dfine_utils.load_yolo_targets(records[0].label_path)
    assert classes.tolist() == [2]
    assert boxes.shape == (1, 4)

    bad_yaml = _write_dataset(tmp_path / "bad", names=list(VEHICLE_CLASSES)[::-1])
    with pytest.raises(ValueError, match="thứ tự 4 lớp"):
        dfine_utils.read_data_yaml(bad_yaml)


def test_dfine_split_uses_last_images_component_and_rejects_empty_split(tmp_path):
    nested_root = tmp_path / "images" / "ds"
    data_yaml = _write_dataset(nested_root)
    records = dfine_utils.read_yolo_split(data_yaml, "train")
    assert len(records) == 1
    assert records[0].label_path == nested_root / "labels" / "train" / "sample.txt"

    empty_root = tmp_path / "empty"
    empty_yaml = _write_dataset(empty_root)
    (empty_root / "images" / "train" / "sample.png").unlink()
    with pytest.raises(ValueError, match=r"Split train không có ảnh"):
        dfine_utils.read_yolo_split(empty_yaml, "train")


def test_vehicle_detector_dfine_accepts_tolerance_then_clips_and_rejects_outside():
    detector = VehicleDetector(_dfine_detector_cfg(), backend=_dfine_backend_stub())
    logits = np.full((1, 300, 4), -8.0, dtype=np.float32)
    logits[0, :2, 2] = 4.0
    boxes = np.zeros((1, 300, 4), dtype=np.float32)
    boxes[0, 0] = [-0.0005, 0.5, 0.3, 0.2]
    boxes[0, 1] = [1.0005, 0.5, 0.3, 0.2]
    lb = LetterboxInfo(6.4, 0, 0, (100, 100), (640, 640))
    detections = detector.decode({"logits": logits, "boxes": boxes}, lb)
    assert len(detections) == 2
    np.testing.assert_allclose(detections[0].box_xyxy[[0, 2]], [0.0, 15.0], atol=1e-4)
    np.testing.assert_allclose(detections[1].box_xyxy[[0, 2]], [85.0, 100.0], atol=1e-4)

    invalid = boxes.copy()
    invalid[0, 0, 0] = -0.0011
    with pytest.raises(ContractMismatchError, match=r"\[-1e-3, 1\+1e-3\]"):
        detector.decode({"logits": logits, "boxes": invalid}, lb)


def test_dfine_default_weight_name_is_selected_by_vehicle_and_pipeline(monkeypatch, tmp_path):
    captured: list[Path] = []

    class Backend:
        def __init__(self, path, **_kwargs):
            captured.append(Path(path))
            self.meta = _dfine_backend_stub().meta

    monkeypatch.setattr(vehicle_module, "OnnxBackend", Backend)
    VehicleDetector({"m1": {"arch": "dfine"}, "runtime": {"provider": "cpu"}})
    assert captured[-1] == Path("weights/vehicle_dfine_n.onnx")

    import edge_alpr.pipeline as pipeline_module

    path_calls: list[Path] = []
    monkeypatch.setattr(pipeline_module, "VehicleDetector", lambda _cfg, path: path_calls.append(Path(path)) or object())
    monkeypatch.setattr(pipeline_module, "_provider_from_backend", lambda *_args: "cpu")
    monkeypatch.setattr(pipeline_module, "PlateVoteAggregator", lambda *_args: object())
    monkeypatch.setattr(pipeline_module, "BatchDispatcher", lambda *_args, **_kwargs: SimpleNamespace(max_plate_batch=1))
    monkeypatch.setattr(pipeline_module, "AsyncReaderWorker", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(pipeline_module, "VehicleTracker", lambda *_args, **_kwargs: object())
    loaded = load_config(config_path=ROOT / "configs/config.yaml", rules_path=ROOT / "configs/plate_rules.yaml")
    cfg = copy.deepcopy(loaded.inference)
    cfg["m1"]["arch"] = "dfine"
    cfg["m1"]["model_path"] = None
    TrafficPipeline(
        cfg, loaded.plate_rules, plate_detector=object(), plate_recognizer=object(),
        weights_dir=tmp_path, enable_worker=False,
    )
    assert path_calls == [tmp_path / "vehicle_dfine_n.onnx"]


class _FakeDfine(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(nn.Conv2d(3, 8, 1), nn.BatchNorm2d(8), nn.ReLU())
        self.classifier = nn.Linear(8, 4)
        self.box_regressor = nn.Linear(8, 4)

    def forward(self, pixel_values, labels=None):
        import torch.nn.functional as F

        features = self.backbone(F.adaptive_avg_pool2d(pixel_values, (4, 4))).mean(dim=(2, 3))
        logits = self.classifier(features).unsqueeze(1).expand(-1, 300, -1)
        boxes = torch.sigmoid(self.box_regressor(features)).unsqueeze(1).expand(-1, 300, -1)
        loss = logits.square().mean() + boxes.square().mean()
        return SimpleNamespace(loss=loss, logits=logits, pred_boxes=boxes)

    def save_pretrained(self, directory, safe_serialization=False):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), directory / "pytorch_model.bin")
        (directory / "config.json").write_text("{}\n", encoding="utf-8")


def test_dfine_dry_run_and_mini_finetune_write_best(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    data_yaml = _write_dataset(tmp_path / "data")
    models: list[_FakeDfine] = []

    def make_model(*_args, **_kwargs):
        model = _FakeDfine()
        models.append(model)
        return model

    monkeypatch.setattr(train_dfine, "build_dfine_model", make_model)
    dry_dir = tmp_path / "dry"
    assert train_dfine.main([
        "--data", str(data_yaml), "--pretrained", "fake", "--batch-size", "1",
        "--device", "cpu", "--no-amp", "--dry-run", "--output-dir", str(dry_dir),
    ]) == 0
    assert not dry_dir.exists()

    output_dir = tmp_path / "run"
    assert train_dfine.main([
        "--data", str(data_yaml), "--pretrained", "fake", "--epochs", "1",
        "--batch-size", "1", "--lr", "0.0001", "--freeze-backbone-epochs", "1",
        "--device", "cpu", "--no-amp", "--output-dir", str(output_dir),
    ]) == 0
    assert (output_dir / "weights" / "best" / "pytorch_model.bin").is_file()
    assert (output_dir / "weights" / "best" / "dfine_meta.json").is_file()
    assert (output_dir / "weights" / "last.pt").is_file()
    assert (output_dir / "config.yaml").is_file()
    assert "val_loss" in (output_dir / "results.csv").read_text(encoding="utf-8").splitlines()[0]
    report = json.loads((output_dir / "train_metrics.json").read_text(encoding="utf-8"))
    assert report["arch"] == "dfine"
    assert report["history"][0]["validation"]["map50"] >= 0.0
    assert report["history"][0]["backbone_frozen"] is True
    assert int(models[-1].backbone[1].num_batches_tracked) == 0


def test_dfine_evaluate_collects_targets_without_forward_monkeypatch(tmp_path):
    data_yaml = _write_dataset(tmp_path / "data")
    records = dfine_utils.read_yolo_split(data_yaml, "val")
    dataset = train_dfine._dataset_type()(records, augment=False)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=train_dfine._collate)

    class GroundTruthDfine(nn.Module):
        def forward(self, pixel_values, labels=None):
            batch = int(pixel_values.shape[0])
            logits = torch.full((batch, 300, 4), -20.0, device=pixel_values.device)
            logits[:, 0, 2] = 20.0
            boxes = torch.zeros((batch, 300, 4), dtype=pixel_values.dtype, device=pixel_values.device)
            boxes[:, 0] = torch.tensor([0.5, 0.5, 0.5, 0.25], device=pixel_values.device)
            return SimpleNamespace(loss=logits.new_zeros(()), logits=logits, pred_boxes=boxes)

    result = train_dfine.evaluate(GroundTruthDfine().eval(), loader, torch.device("cpu"))
    assert np.isfinite(result["val_loss"])
    assert result["map50"] > 0.99


def test_dfine_export_graph_metadata_parity_and_runtime(monkeypatch, tmp_path):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    checkpoint = tmp_path / "best"
    checkpoint.mkdir()
    (checkpoint / "pytorch_model.bin").write_bytes(b"fake state")
    (checkpoint / "dfine_meta.json").write_text(json.dumps({"arch": "dfine", "class_names": list(VEHICLE_CLASSES)}), encoding="utf-8")
    monkeypatch.setattr(export_dfine_onnx, "load_dfine_checkpoint", lambda _path: _FakeDfine().eval())
    output = tmp_path / "vehicle_dfine_n.onnx"
    data_yaml = _write_dataset(tmp_path / "val-data")
    args = export_dfine_onnx.build_parser().parse_args([
        "--weights", str(checkpoint), "--output", str(output), "--device", "cpu",
        "--val-data", str(data_yaml),
    ])
    report = export_dfine_onnx.export_model(args)
    sidecar = json.loads(output.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert sidecar["module"] == "m1_vehicle" and sidecar["arch"] == "dfine"
    assert sidecar["outputs"][0]["shape"] == [1, 300, 4]
    assert sidecar["outputs"][1]["shape"] == [1, 300, 4]
    assert sidecar["onnx_sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
    assert sidecar["export"]["runtime_vehicle_detector_samples"] == report["runtime_samples"]
    assert max(report["parity_max_abs_diff"].values()) < 1e-3
    assert report["runtime_samples"] == 1
    assert report["val_data_parity"]["samples"] == 1
    graph = onnx.load(str(output))
    embedded = {item.key: item.value for item in graph.metadata_props}
    assert embedded["module"] == embedded["edge_alpr.module"] == "m1_vehicle"
    assert embedded["arch"] == embedded["edge_alpr.arch"] == "dfine"
    assert json.loads(embedded["class_names"]) == list(VEHICLE_CLASSES)
