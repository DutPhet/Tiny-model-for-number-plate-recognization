from __future__ import annotations

import json
import sys
from copy import deepcopy
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from edge_alpr.backend import ModelMeta, OnnxBackend
from edge_alpr.config import ConfigError, _validate_yaml_config, load_config
from edge_alpr.detect.vehicle import VehicleDetector
from edge_alpr.exceptions import ContractMismatchError
from edge_alpr.plate.ocr import PlateRecognizer, ctc_greedy_decode
from edge_alpr.plate.unwrap import prepare_ocr_image
from edge_alpr.types import PLATE_CHARSET, VEHICLE_CLASSES, LetterboxInfo
from edge_alpr.cli import build_parser


def _vehicle_config() -> dict:
    return {
        "m1": {
            "arch": "auto", "input_hw": [384, 640], "score_floor": 0.25,
            "nms_iou": 0.60, "max_det": 60, "classes": list(VEHICLE_CLASSES),
        },
        "camera": {
            "ignore_polygons": [[
                [0.65, 0.20], [0.85, 0.20], [0.85, 0.60], [0.65, 0.60],
            ]],
        },
        "guard": {
            "min_w_ratio": 0.022, "min_h_ratio": 0.045, "max_area_ratio": 0.80,
            "max_aspect_hw": {"car": 1.6, "default": 1.6},
        },
        "runtime": {"provider": "cpu"},
    }


def _lpr_probabilities(text: str, timesteps: int = 18) -> np.ndarray:
    path: list[int] = []
    for char in text:
        path.extend((PLATE_CHARSET.index(char) + 1, 0))
    path.extend([0] * max(0, timesteps - len(path)))
    path = path[:timesteps]
    values = np.full((timesteps, len(PLATE_CHARSET) + 1), 1e-4, dtype=np.float32)
    for index, token in enumerate(path):
        values[index, token] = 1.0
    values /= values.sum(axis=1, keepdims=True)
    return values[None, ...]


def test_v50_model_meta_defaults_remain_loadable(tmp_path):
    vehicle_path = tmp_path / "vehicle.meta.json"
    vehicle_path.write_text(json.dumps({
        "module": "m1_vehicle",
        "input_hw": [384, 640],
        "class_names": list(VEHICLE_CLASSES),
        "output_layout": "yolo_cxcywh_cls",
    }), encoding="utf-8")
    vehicle_meta = ModelMeta.from_path(vehicle_path)
    assert vehicle_meta.arch == "yolo"
    assert vehicle_meta.preprocess["resize_mode"] == "letterbox"
    assert vehicle_meta.preprocess["color_order"] == "RGB"
    assert vehicle_meta.postprocess["blank_idx"] == 0
    assert vehicle_meta.outputs is None

    ocr_path = tmp_path / "ocr.meta.json"
    ocr_path.write_text(json.dumps({
        "module": "m3_ocr",
        "charset": PLATE_CHARSET,
        "input": {"shape": ["batch", 3, 48, 224]},
        "output": {"layout": "ctc_probs_NTC", "shape": ["batch", "T>=21", 32]},
    }), encoding="utf-8")
    ocr_meta = ModelMeta.from_path(ocr_path)
    assert ocr_meta.arch == "ppocr"
    assert ocr_meta.input_hw == (48, 224)
    assert ocr_meta.postprocess["min_timesteps"] == 21

    lpr_path = tmp_path / "lprnet.meta.json"
    lpr_path.write_text(json.dumps({
        "module": "m3_ocr", "arch": "lprnet", "input_hw": [24, 94],
        "charset": PLATE_CHARSET, "output_layout": "ctc_probs_NTC",
    }), encoding="utf-8")
    lpr_meta = ModelMeta.from_path(lpr_path)
    assert lpr_meta.preprocess["resize_mode"] == "stretch"
    assert lpr_meta.preprocess["color_order"] == "BGR"
    assert lpr_meta.postprocess["min_timesteps"] == 18


def test_config_accepts_comparison_arches_and_shapes():
    loaded = load_config()
    cfg = deepcopy(loaded.inference)
    cfg["m1"].update(arch="dfine", input_hw=[640, 640])
    cfg["m3"].update(arch="lprnet", input_hw=[24, 94])
    _validate_yaml_config(cfg, loaded.plate_rules)

    cfg["m1"]["arch"] = "unknown"
    with pytest.raises(ConfigError, match="m1.arch"):
        _validate_yaml_config(cfg, loaded.plate_rules)


class _FakeNode:
    def __init__(self, name, shape):
        self.name = name
        self.shape = shape


class _FakeOnnxSession:
    def __init__(self, *_args, **_kwargs):
        self.outputs = {
            "logits": np.zeros((1, 2, 4), dtype=np.float32),
            "boxes": np.zeros((1, 2, 4), dtype=np.float32),
        }

    def get_modelmeta(self):
        return SimpleNamespace(custom_metadata_map={})

    def get_inputs(self):
        return [_FakeNode("images", [1, 3, 8, 8])]

    def get_outputs(self):
        return [
            _FakeNode("logits", [1, 2, 4]),
            _FakeNode("boxes", [1, 2, 4]),
        ]

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def run(self, output_names, _feeds):
        return [self.outputs[name] for name in output_names]


def test_onnx_backend_runs_and_validates_multiple_outputs(tmp_path, monkeypatch):
    fake_ort = ModuleType("onnxruntime")
    fake_ort.get_available_providers = lambda: ["CPUExecutionProvider"]
    fake_ort.InferenceSession = _FakeOnnxSession
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    model_path = tmp_path / "dfine.onnx"
    model_path.write_bytes(b"stub")
    meta_path = tmp_path / "dfine.meta.json"
    meta_path.write_text(json.dumps({
        "module": "m1_vehicle", "arch": "dfine", "input_hw": [8, 8],
        "class_names": list(VEHICLE_CLASSES), "input": {"name": "images", "shape": [1, 3, 8, 8]},
        "outputs": [
            {"name": "logits", "role": "logits", "shape": [1, 2, 4]},
            {"name": "boxes", "role": "boxes", "shape": [1, 2, 4]},
        ],
    }), encoding="utf-8")

    backend = OnnxBackend(model_path, meta_path, expected_module="m1", provider="cpu")
    batch = np.zeros((1, 3, 8, 8), dtype=np.float32)
    values = backend.run_outputs(batch)
    assert set(values) == {"logits", "boxes"}
    assert values["logits"].shape == (1, 2, 4)
    with pytest.raises(ContractMismatchError, match="run_outputs"):
        backend.run(batch)

    backend.session.outputs["boxes"] = np.zeros((2, 2, 4), dtype=np.float32)
    with pytest.raises(ContractMismatchError, match="batch=2"):
        backend.run_outputs(batch)


class _DfineStub:
    def __init__(self, meta, outputs):
        self.meta = meta
        self.outputs = outputs
        self.batch = None

    def run_outputs(self, batch):
        self.batch = np.asarray(batch).copy()
        return self.outputs

    def run(self, _batch):
        raise AssertionError("D-FINE path must call run_outputs")


def _dfine_stub_outputs():
    logits = np.full((1, 300, 4), -10.0, dtype=np.float32)
    boxes = np.zeros((1, 300, 4), dtype=np.float32)
    logits[0, :4, 2] = 3.0
    boxes[0, 0] = [0.25, 0.45, 0.30, 0.20]
    boxes[0, 1] = boxes[0, 0]
    boxes[0, 2] = [0.75, 0.45, 0.30, 0.20]
    boxes[0, 3] = [0.25, 0.45, 0.01, 0.20]
    return {"logits": logits, "boxes": boxes}


def test_vehicle_detector_dfine_sigmoid_coordinates_filters_and_nms_free():
    meta = SimpleNamespace(
        module="m1_vehicle", arch="dfine", input_hw=(640, 640),
        class_names=VEHICLE_CLASSES,
        preprocess={
            "resize_mode": "letterbox", "pad_value": 114, "color_order": "RGB",
            "mean": 0.0, "std": 1.0, "scale": 1.0 / 255.0,
        },
        postprocess={"use_nms": False},
        outputs=[{"name": "logits", "role": "logits"}, {"name": "boxes", "role": "boxes"}],
    )
    backend = _DfineStub(meta, _dfine_stub_outputs())
    detector = VehicleDetector(_vehicle_config(), backend=backend)
    frame = np.full((100, 200, 3), (10, 20, 30), dtype=np.uint8)
    detections = detector.detect(frame)

    assert backend.batch.shape == (1, 3, 640, 640)
    np.testing.assert_allclose(backend.batch[0, :, 200, 200], np.asarray([30, 20, 10]) / 255.0, atol=1e-6)
    assert len(detections) == 2  # duplicate queries survive the default NMS-free path
    np.testing.assert_allclose(detections[0].box_xyxy, [20, 20, 80, 60], atol=1e-5)
    np.testing.assert_allclose(detections[1].box_xyxy, detections[0].box_xyxy, atol=1e-5)
    assert detections[0].score == pytest.approx(1.0 / (1.0 + np.exp(-3.0)))
    assert all(item.cls_id == 2 for item in detections)

    meta.postprocess["use_nms"] = True
    nms_detector = VehicleDetector(_vehicle_config(), backend=_DfineStub(meta, _dfine_stub_outputs()))
    assert len(nms_detector.detect(frame)) == 1


def test_dfine_runtime_class_floors_filter_before_max_det_and_eval_bypasses_them():
    meta = SimpleNamespace(
        module="m1_vehicle", arch="dfine", input_hw=(640, 640),
        class_names=VEHICLE_CLASSES,
        preprocess={
            "resize_mode": "letterbox", "pad_value": 114, "color_order": "RGB",
            "mean": 0.0, "std": 1.0, "scale": 1.0 / 255.0,
        },
        postprocess={"use_nms": False},
        outputs=[{"name": "logits", "role": "logits"}, {"name": "boxes", "role": "boxes"}],
    )
    logits = np.full((1, 300, 4), -10.0, dtype=np.float32)
    boxes = np.zeros((1, 300, 4), dtype=np.float32)
    logits[0, :45, 2] = np.log(0.49 / 0.51)
    logits[0, 45:50, 1] = np.log(0.35 / 0.65)
    boxes[0, :50] = [0.25, 0.80, 0.10, 0.10]
    raw = {"logits": logits, "boxes": boxes}
    lb = LetterboxInfo(1.0, 0.0, 0.0, (640, 640), (640, 640))

    runtime_cfg = _vehicle_config()
    runtime_cfg["m1"].update({
        "arch": "dfine", "score_floor": 0.22, "max_det": 6,
        "per_class_track_floor": {"truck": 0.50, "bus": 0.50},
    })
    runtime = VehicleDetector(runtime_cfg, backend=_DfineStub(meta, raw))
    runtime_detections = runtime._decode_dfine(raw, lb)
    assert len(runtime_detections) == 5
    assert {item.cls_id for item in runtime_detections} == {1}

    eval_cfg = _vehicle_config()
    eval_cfg["m1"].update({
        "arch": "dfine", "score_floor": 0.001, "max_det": 6,
        "per_class_track_floor": {"truck": 0.50, "bus": 0.50},
    })
    evaluation = VehicleDetector(eval_cfg, backend=_DfineStub(meta, raw))
    eval_detections = evaluation._decode_dfine(raw, lb)
    assert len(eval_detections) == 6
    assert {item.cls_id for item in eval_detections} == {2}


class _LprStub:
    def __init__(self, output):
        self.meta = SimpleNamespace(
            module="m3_ocr", arch="lprnet", input_hw=(24, 94), charset=PLATE_CHARSET,
            preprocess={
                "resize_mode": "stretch", "color_order": "BGR", "mean": 0.5,
                "std": 0.5, "scale": 1.0 / 255.0,
            },
            postprocess={"blank_idx": 0, "min_timesteps": 18},
        )
        self.output = output
        self.batch = None

    def run(self, batch):
        self.batch = np.asarray(batch).copy()
        return self.output


def test_lprnet_preprocess_and_ctc_decode_both_time_layouts():
    plate = np.full((36, 150, 3), (255, 0, 0), dtype=np.uint8)
    for layout in ("plate_1line", "plate_2line"):
        tensor = prepare_ocr_image(
            plate, layout, target_hw=(24, 94), resize_mode="stretch", color_order="BGR",
        )
        assert tensor.shape == (3, 24, 94)
        assert tensor.dtype == np.float32
        assert tensor[0, 12, 47] > 0.99 and tensor[2, 12, 47] < -0.99

    output = _lpr_probabilities("30K12345")
    decoded_ntv = ctc_greedy_decode(output, blank_idx=0)
    decoded_nvt = ctc_greedy_decode(output.transpose(0, 2, 1), blank_idx=0)
    assert decoded_ntv[0].raw_text == decoded_nvt[0].raw_text == "30K12345"

    batched = np.concatenate((output, output), axis=0)
    backend = _LprStub(batched)
    cfg = {"m3": {"arch": "lprnet", "charset": PLATE_CHARSET, "input_hw": [48, 224]}}
    recognizer = PlateRecognizer(cfg, backend=backend)
    results = recognizer.recognize_batch([(plate, "plate_1line"), (plate, "plate_2line")])
    assert recognizer.input_hw == (24, 94)
    assert backend.batch.shape == (2, 3, 24, 94)
    assert [item.clean_text for item in results] == ["30K12345", "30K12345"]


def test_cli_model_override_flags_preserve_none_defaults():
    parser = build_parser()
    defaults = parser.parse_args(["--source", "sample.mp4"])
    assert defaults.m1_model is None and defaults.m3_model is None

    overrides = parser.parse_args([
        "--source", "sample.mp4", "--m1-model", "weights/vehicle_dfine_n.onnx",
        "--m3-model", "weights/plate_rec_lprnet.onnx",
    ])
    assert overrides.m1_model.as_posix() == "weights/vehicle_dfine_n.onnx"
    assert overrides.m3_model.as_posix() == "weights/plate_rec_lprnet.onnx"


def test_cli_forwards_model_overrides_and_leaves_defaults_unset(monkeypatch):
    import cv2

    from edge_alpr import pipeline as pipeline_module
    from edge_alpr import visualize as visualize_module
    from edge_alpr.cli import main

    frame = np.zeros((12, 16, 3), dtype=np.uint8)
    monkeypatch.setattr(cv2, "imread", lambda *_args, **_kwargs: frame.copy())
    monkeypatch.setattr(visualize_module, "draw_frame_annotations", lambda image, *_args: image)
    received: list[dict] = []

    class _Pipeline:
        def process_image(self, image):
            assert image.shape == frame.shape
            return SimpleNamespace(
                mode="traffic", blur_plates_active=False,
            )

        def shutdown(self):
            pass

    def _create_pipeline(_cfg, _rules, **kwargs):
        received.append(kwargs)
        return _Pipeline()

    monkeypatch.setattr(pipeline_module, "create_pipeline", _create_pipeline)
    assert main(["--source", "still.png"]) == 0
    assert received[-1]["m1_model_path"] is None
    assert received[-1]["m3_model_path"] is None

    assert main([
        "--source", "still.png", "--m1-model", "weights/vehicle_dfine_n.onnx",
        "--m3-model", "weights/plate_rec_lprnet.onnx",
    ]) == 0
    assert Path(received[-1]["m1_model_path"]).as_posix() == "weights/vehicle_dfine_n.onnx"
    assert Path(received[-1]["m3_model_path"]).as_posix() == "weights/plate_rec_lprnet.onnx"
