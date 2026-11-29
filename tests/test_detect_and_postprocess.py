"""Synthetic unit tests for M1/M2 decode and shared post-processing."""

from __future__ import annotations

import numpy as np
import pytest
from dataclasses import replace

from edge_alpr.contracts import ContractMismatchError, ModelMeta
from edge_alpr.detect.plate import PlateDetector
from edge_alpr.detect.vehicle import VehicleDetector
from edge_alpr.postprocess import letterbox, postprocess_m1, unletterbox_xyxy
from edge_alpr.types import LetterboxInfo, PLATE_LAYOUTS, VEHICLE_CLASSES


def _meta(module: str) -> ModelMeta:
    if module == "m1_vehicle":
        input_hw, output_shape, classes = (384, 640), [1, 10, 5040], list(VEHICLE_CLASSES)
    else:
        input_hw, output_shape, classes = (320, 320), ["B", 6, 2100], list(PLATE_LAYOUTS)
    return ModelMeta(
        schema_version=3,
        module=module,
        framework={"name": "synthetic", "version": "1"},
        base_weights="synthetic",
        input={
            "shape": [1, 3, *input_hw],
            "dtype": "float32",
            "color_order": "RGB",
            "scale": 1.0 / 255.0,
            "mean": [0.0, 0.0, 0.0],
            "std": [1.0, 1.0, 1.0],
            "pad_value": 114,
        },
        output={
            "shape": output_shape,
            "layout": "yolo_cxcywh_cls",
            "score_activation": "sigmoid",
        },
        train_meta={},
        onnx_sha256="0" * 64,
        class_names=classes,
    )


class _BatchBackend:
    def __init__(self, output: np.ndarray):
        self.output = output

    def run(self, batch: np.ndarray) -> np.ndarray:
        assert batch.shape[0] == self.output.shape[0]
        return self.output


def _set_anchor(raw: np.ndarray, anchor: int, box: tuple[float, float, float, float], score: float, cls: int = 1):
    raw[0, :4, anchor] = box
    raw[0, 4 + cls, anchor] = score


@pytest.mark.parametrize("src_hw", [(720, 1280), (600, 800)])
def test_letterbox_round_trip_for_16_9_and_4_3(src_hw):
    meta = _meta("m1_vehicle")
    src_h, src_w = src_hw
    image = np.full((src_h, src_w, 3), 17, dtype=np.uint8)
    boxed, info = letterbox(image, meta)
    source_box = np.asarray([[src_w * 0.2, src_h * 0.25, src_w * 0.8, src_h * 0.75]], dtype=np.float32)
    projected = source_box.copy()
    projected[..., (0, 2)] = projected[..., (0, 2)] * info.scale + info.pad_x
    projected[..., (1, 3)] = projected[..., (1, 3)] * info.scale + info.pad_y

    assert boxed.shape == (384, 640, 3)
    assert boxed.dtype == np.uint8
    assert unletterbox_xyxy(projected, info) == pytest.approx(source_box, abs=1e-4)
    if src_w / src_h > 1.7:
        assert info.pad_y == 12
        assert info.pad_x == 0
    else:
        assert info.pad_x == 64
        assert info.pad_y == 0


def test_m1_decodes_synthetic_5040_anchor_tensor_and_checks_contract(config_dir):
    from edge_alpr.config import load_config

    meta = _meta("m1_vehicle")
    detector = VehicleDetector(object(), meta, load_config(config_dir).inference)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    tensor, lb = detector.preprocess(frame)
    raw = np.zeros((1, 10, 5040), dtype=np.float32)
    # Source box (440, 350, 840, 550) under 16:9 letterbox.
    _set_anchor(raw, 17, (320.0, 237.0, 200.0, 100.0), 0.91, cls=1)

    detections = detector.decode(raw, lb)
    assert tensor.shape == (1, 3, 384, 640)
    assert len(detections) == 1
    assert detections[0].box_xyxy == pytest.approx((440.0, 350.0, 840.0, 550.0))
    assert detections[0].cls_id == 1
    assert detections[0].score == pytest.approx(0.91)

    bad_meta = replace(meta, output={**meta.output, "layout": "other"})
    with pytest.raises(ContractMismatchError, match="output.layout"):
        VehicleDetector(object(), bad_meta, {})


def test_m2_decodes_batch_of_two_synthetic_2100_anchor_tensors():
    meta = _meta("m2_plate")
    raw = np.zeros((2, 6, 2100), dtype=np.float32)
    for batch_idx in range(2):
        raw[batch_idx, :4, 9] = (160.0, 160.0, 160.0, 48.0)
        raw[batch_idx, 4 + batch_idx, 9] = 0.8 + batch_idx * 0.1
    detector = PlateDetector(_BatchBackend(raw), meta, {"priority": {"k": 2}, "m2": {"score_thresh": 0.4}})
    rois = [np.full((100, 200, 3), value, dtype=np.uint8) for value in (20, 40)]

    results = detector.detect_batch(
        rois,
        vehicle_boxes_xyxy=[(0.0, 0.0, 200.0, 100.0)] * 2,
        vehicle_y2_raw=[80.0, 80.0],
    )
    assert len(results) == 2
    assert [result["plate_layout"] for result in results] == ["plate_1line", "plate_2line"]
    assert [result["plate_det_conf"] for result in results] == pytest.approx([0.8, 0.9])
    assert results[0]["plate_box_xyxy"] == pytest.approx((50.0, 35.0, 150.0, 65.0))
    assert results[0]["plate_box_rel"] == pytest.approx((0.25, 0.4375, 0.75, 0.8125))
    assert results[0]["plate_crop"].size > 0
    assert results[0]["sharpness"] is not None


def test_m1_guardrail_order_preserves_raw_bottom_and_applies_all_seven_steps():
    lb = LetterboxInfo(1.0, 0.0, 0.0, (100, 100), (100, 100))
    cfg = {
        "class_names": list(VEHICLE_CLASSES),
        "m1": {
            "score_floor": 0.25,
            "nms_iou": 0.60,
            "max_det": 60,
            "hood_cutoff_ratio": 0.70,
            "horizon_y_ratio": 0.40,
        },
        "guard": {
            "min_w_ratio": 0.05,
            "min_h_ratio": 0.05,
            "max_aspect_hw": {name: 2.6 for name in VEHICLE_CLASSES},
            "max_area_ratio": 0.55,
            "bottom_touch_min_score": 0.40,
        },
    }
    raw = np.zeros((1, 10, 5040), dtype=np.float32)
    _set_anchor(raw, 0, (50.0, 62.0, 40.0, 30.0), 0.90)  # Raw y2=77, clipped to 70.
    _set_anchor(raw, 1, (20.0, 60.0, 10.0, 20.0), 0.35)  # Bottom touch below score gate.
    _set_anchor(raw, 2, (80.0, 30.0, 10.0, 10.0), 0.90)  # Below horizon.
    _set_anchor(raw, 3, (20.0, 20.0, 4.0, 10.0), 0.90)   # Below min width.
    _set_anchor(raw, 4, (60.0, 20.0, 10.0, 10.0), 0.24)  # Below score floor.

    detections = postprocess_m1(raw, lb, cfg)
    assert len(detections) == 1
    assert detections[0].y2_raw == pytest.approx(77.0)
    assert detections[0].box_xyxy[3] == pytest.approx(70.0)
    assert detections[0].touched_bottom is True

    # The horizon check follows hood clipping: an otherwise tall raw box is
    # rejected when its clipped bottom lies above the configured horizon.
    cfg["m1"]["horizon_y_ratio"] = 0.72
    assert postprocess_m1(raw, lb, cfg) == []


def test_m1_nms_is_class_agnostic_and_keeps_highest_scoring_class():
    lb = LetterboxInfo(1.0, 0.0, 0.0, (200, 200), (200, 200))
    cfg = {
        "class_names": list(VEHICLE_CLASSES),
        "m1": {"score_floor": 0.25, "nms_iou": 0.60, "max_det": 60, "hood_cutoff_ratio": 1.0},
        "guard": {"min_w_ratio": 0.01, "min_h_ratio": 0.01, "max_area_ratio": 0.9,
                  "bottom_touch_min_score": 0.4, "max_aspect_hw": {name: 3.0 for name in VEHICLE_CLASSES}},
    }
    raw = np.zeros((1, 10, 5040), dtype=np.float32)
    _set_anchor(raw, 0, (100.0, 100.0, 80.0, 60.0), 0.9, cls=1)
    _set_anchor(raw, 1, (101.0, 100.0, 80.0, 60.0), 0.8, cls=3)

    detections = postprocess_m1(raw, lb, cfg)
    assert len(detections) == 1
    assert detections[0].cls_id == 1
    assert detections[0].score == pytest.approx(0.9)
