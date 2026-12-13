"""Synthetic tests for ONNX model wrappers used by the v5.1 runtime."""

from __future__ import annotations

import numpy as np
import pytest

from edge_alpr.detect.plate import PLATE_CLASSES, PlateDetector, crop_plate_from_roi
from edge_alpr.detect.vehicle import VehicleDetector
from edge_alpr.detect.yolo_utils import decode_yolo_batch, nms_boxes, prepare_yolo_batch
from edge_alpr.plate.ocr import OcrDecodeResult, PlateRecognizer, ctc_greedy_decode
from edge_alpr.types import Detection, PLATE_CHARSET, VEHICLE_CLASSES


def _config() -> dict:
    return {
        "runtime": {"provider": "cpu"},
        "m1": {
            "input_hw": [384, 640], "score_floor": 0.25,
            "nms_iou": 0.60, "max_det": 60, "classes": list(VEHICLE_CLASSES),
        },
        "roi": {"letterbox_hw": [384, 384]},
        "m2": {
            "score_thresh": 0.40, "nms_iou": 0.50, "top_k": 1,
            "crop_pad_ratio": 0.04, "classes": list(PLATE_CLASSES),
        },
        "m3": {
            "input_hw": [48, 224], "split_band": [0.40, 0.62],
            "split_overlap_px": 2, "charset": PLATE_CHARSET,
        },
    }


class _StubBackend:
    def __init__(self, output_factory):
        self.output_factory = output_factory
        self.calls: list[np.ndarray] = []

    def run(self, batch: np.ndarray) -> np.ndarray:
        self.calls.append(np.asarray(batch).copy())
        return self.output_factory(np.asarray(batch))


def _yolo_output(
    batch_size: int,
    num_classes: int,
    boxes: list[tuple[float, float, float, float]],
    class_scores: list[tuple[int, float]],
) -> np.ndarray:
    output = np.zeros((batch_size, 4 + num_classes, len(boxes)), dtype=np.float32)
    for batch_id in range(batch_size):
        for index, (box, (class_id, score)) in enumerate(zip(boxes, class_scores)):
            output[batch_id, :4, index] = box
            output[batch_id, 4 + class_id, index] = score
    return output


def test_m1_geometry_unions_parts_preserves_bottom_and_avoids_distant_vehicle():
    from edge_alpr.detect.vehicle import _merge_vehicle_detections

    rider = Detection([20, 10, 100, 130], score=.96, cls_id=1)
    body = Detection([35, 95, 86, 137], score=.7, cls_id=1, touched_bottom=True, y2_raw=142)
    merged, = _merge_vehicle_detections([body, rider])
    assert merged.score == .96 and merged.cls_id == 1
    assert merged.touched_bottom and merged.y2_raw == 142
    np.testing.assert_array_equal(merged.box_xyxy, [20, 10, 100, 137])
    rear = Detection([21, 10, 99, 85], score=.8, cls_id=1)
    assert _merge_vehicle_detections([rider, rear]) == [rider, rear]


def test_m1_geometry_splits_and_cross_class_iou_only():
    from edge_alpr.detect.vehicle import _merge_vehicle_detections

    a = Detection([10, 5, 60, 105], .9, 1)
    b = Detection([28, 10, 78, 104], .8, 1)
    merged, = _merge_vehicle_detections([a, b])
    np.testing.assert_array_equal(merged.box_xyxy, [10, 5, 78, 105])
    truck = Detection([10, 5, 60, 105], .7, 2)
    small_car = Detection([20, 40, 40, 65], .6, 0)
    assert _merge_vehicle_detections([truck, small_car, a]) == [a, small_car]


def _tokens(text: str) -> list[int]:
    return [PLATE_CHARSET.index(char) + 1 for char in text]


def _ctc_probs(text: str, *, steps: int | None = None) -> np.ndarray:
    labels = _tokens(text)
    path = [0]
    for token in labels:
        path.extend((token, token, 0))
    if steps is not None:
        path = path[:steps]
    classes = len(PLATE_CHARSET) + 1
    output = np.full((1, len(path), classes), 0.1 / (classes - 1), dtype=np.float32)
    for time, token in enumerate(path):
        output[0, time, token] = 0.9
    return output


def test_yolo_batch_decode_round_trip_for_both_layouts_and_class_agnostic_nms():
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    batch, params = prepare_yolo_batch([frame], (384, 640))
    assert batch.shape == (1, 3, 384, 640)
    assert batch.dtype == np.float32 and batch.flags.c_contiguous

    # Source box (300, 200, 700, 400) mapped by scale=.5 and vertical pad=12.
    raw = np.zeros((1, 10, 3), dtype=np.float32)
    raw[0, :4, 0] = (250.0, 162.0, 200.0, 100.0)
    raw[0, 5, 0] = 0.91
    # Exact duplicate geometry with a different winning class must still be suppressed.
    raw[0, :4, 1] = (250.0, 162.0, 200.0, 100.0)
    raw[0, 4, 1] = 0.80
    raw[0, :4, 2] = (80.0, 80.0, 20.0, 20.0)
    raw[0, 6, 2] = 0.20

    first = decode_yolo_batch(raw, 6, [(720, 1280)], params, 0.25, 0.60, 60)[0]
    second = decode_yolo_batch(raw.transpose(0, 2, 1), 6, [(720, 1280)], params, 0.25, 0.60, 60)[0]
    assert len(first) == len(second) == 1
    np.testing.assert_allclose(first[0].box_xyxy, [300, 200, 700, 400], atol=0.5)
    np.testing.assert_allclose(second[0].box_xyxy, first[0].box_xyxy, atol=0.5)
    assert first[0].score == pytest.approx(0.91)
    assert first[0].cls_id == 1
    assert nms_boxes(
        np.array([[0, 0, 10, 10], [0, 0, 10, 10]], dtype=np.float32),
        np.array([0.8, 0.9], dtype=np.float32),
        0.5,
        10,
    ).tolist() == [1]


@pytest.mark.parametrize(("offset", "expected"), [(31, [1, 2]), (28, [1])])
def test_m1_standard_nms_keeps_different_classes_until_cross_class_cutoff(offset, expected):
    cfg = _config()
    cfg["m1"]["nms_iou"] = .50
    raw = _yolo_output(1, 4, [(150, 140, 100, 100), (150 + offset, 140, 100, 100)],
                       [(1, .8), (2, .7)])
    detector = VehicleDetector(cfg, backend=_StubBackend(lambda _: raw))
    assert [d.cls_id for d in detector.detect(np.zeros((384, 640, 3), np.uint8))] == expected


def test_yolo_bottom_touch_preserves_raw_y2_and_vehicle_detector_di():
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    raw = _yolo_output(1, 4, [(250.0, 375.0, 80.0, 50.0)], [(1, 0.9)])
    backend = _StubBackend(lambda batch: raw)
    detector = VehicleDetector(_config(), backend=backend)
    found = detector.detect(frame)
    assert len(found) == 1
    assert found[0].y2_raw > 720.0
    assert found[0].touched_bottom is True
    assert found[0].box_xyxy[3] == pytest.approx(720.0)
    assert len(backend.calls) == 1 and backend.calls[0].shape[0] == 1


def test_vehicle_v5_guardrails_keep_float32_box_with_score_point_eight():
    detector = VehicleDetector(_config(), backend=_StubBackend(lambda batch: batch))
    detection = Detection(
        box_xyxy=np.asarray([100, 100, 200, 200], dtype=np.float32),
        score=0.8,
        cls_id=2,
    )

    kept = detector._apply_v5_guardrails([detection], (384, 640))

    assert len(kept) == 1 and kept[0] is detection


def test_plate_detector_batch_once_apply_limits_and_skip_empty():
    cfg = _config()
    rois = [np.zeros((384, 384, 3), dtype=np.uint8) for _ in range(2)]
    plate_raw = _yolo_output(
        2, 2,
        [(70, 80, 30, 20), (170, 180, 30, 20), (270, 280, 30, 20)],
        [(0, 0.8), (1, 0.95), (0, 0.7)],
    )
    plate_backend = _StubBackend(lambda batch: plate_raw)
    plate_detector = PlateDetector(cfg, backend=plate_backend)
    assert plate_detector.detect_batch([]) == []
    plates = plate_detector.detect_batch(rois)
    assert [len(item) for item in plates] == [1, 1]
    assert [item[0].cls_id for item in plates] == [1, 1]
    assert len(plate_backend.calls) == 1
    assert plate_backend.calls[0].shape == (2, 3, 384, 384)



def test_plate_detector_new_batch_skips_empty_rois_and_restores_positions():
    cfg = _config()
    raw = _yolo_output(2, 2, [(192, 192, 96, 96)], [(0, 0.9)])
    backend = _StubBackend(lambda batch: raw)
    detector = PlateDetector(cfg, backend=backend)
    valid = np.zeros((32, 40, 3), dtype=np.uint8)
    rois = [
        None,
        np.zeros((0, 40, 3), dtype=np.uint8),
        np.zeros((32, 0, 3), dtype=np.uint8),
        np.zeros((32, 40), dtype=np.uint8),
        valid,
        valid.copy(),
    ]

    results = detector.detect_batch(rois)

    assert [len(item) for item in results] == [0, 0, 0, 0, 1, 1]
    assert len(backend.calls) == 1
    assert backend.calls[0].shape == (2, 3, 384, 384)

    empty_backend = _StubBackend(lambda batch: np.empty((len(batch), 6, 1), dtype=np.float32))
    empty_detector = PlateDetector(cfg, backend=empty_backend)
    assert empty_detector.detect_batch(rois[:4]) == [[], [], [], []]
    assert empty_backend.calls == []


def test_crop_plate_from_roi_expands_and_clamps_edges():
    roi = np.arange(20 * 30 * 3, dtype=np.uint8).reshape(20, 30, 3)
    crop = crop_plate_from_roi(roi, np.array([1, 2, 11, 12], dtype=np.float32), 0.10)
    assert crop.shape[:2] == (12, 12)
    np.testing.assert_array_equal(crop, roi[1:13, 0:12])
    edge_crop = crop_plate_from_roi(roi, np.array([0, 0, 10, 10], dtype=np.float32), 0.10)
    assert edge_crop.shape[:2] == (11, 11)
    empty = crop_plate_from_roi(roi, np.array([8, 8, 4, 4], dtype=np.float32))
    assert empty.shape == (0, 0, 3)


def test_ctc_greedy_probabilities_logits_and_blank_only():
    text = "30K12345"
    labels = _tokens(text)
    path = [0, labels[0], labels[0], 0, labels[1], labels[2], 0]
    path.extend(labels[3:])
    probs = np.full((1, len(path), len(PLATE_CHARSET) + 1), 0.1 / len(PLATE_CHARSET), dtype=np.float32)
    for time, token in enumerate(path):
        probs[0, time, token] = 0.9

    decoded_probs = ctc_greedy_decode(probs)
    decoded_logits = ctc_greedy_decode(np.log(probs).transpose(0, 2, 1))
    assert decoded_probs[0].raw_text == text
    assert decoded_probs[0].clean_text == text
    assert decoded_probs[0].char_confs == pytest.approx((0.9,) * len(text))
    assert decoded_probs[0].conf_mean == pytest.approx(0.9)
    assert decoded_probs[0].conf_min == pytest.approx(0.9)
    assert decoded_logits[0].raw_text == text

    blank = np.zeros((1, 3, len(PLATE_CHARSET) + 1), dtype=np.float32)
    blank[:, :, 0] = 1.0
    blank_result = ctc_greedy_decode(blank)[0]
    assert blank_result == OcrDecodeResult("", "", 0.0, 0.0, ())


def test_plate_recognizer_batches_mixed_layouts_with_one_backend_call():
    cfg = _config()
    output = np.concatenate((_ctc_probs("30K12345"), _ctc_probs("29A12345")), axis=0)
    backend = _StubBackend(lambda batch: output)
    recognizer = PlateRecognizer(cfg, backend=backend)
    plate = np.full((32, 120, 3), 120, dtype=np.uint8)
    results = recognizer.recognize_batch([(plate, "plate_1line"), (plate, "plate_2line")])
    assert [result.clean_text for result in results] == ["30K12345", "29A12345"]
    assert len(backend.calls) == 1
    assert backend.calls[0].shape == (2, 3, 48, 224)
    assert recognizer.recognize_batch([]) == []


def test_onnx_backend_accepts_symbolic_spatial_input_dimensions(tmp_path):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    import json
    from onnx import TensorProto, helper

    from edge_alpr.backend import OnnxBackend

    model_path = tmp_path / "dynamic_spatial.onnx"
    meta_path = tmp_path / "dynamic_spatial.meta.json"
    image_input = helper.make_tensor_value_info("images", TensorProto.FLOAT, ["batch", 3, "height", "width"])
    image_output = helper.make_tensor_value_info("features", TensorProto.FLOAT, ["batch", 3, "height", "width"])
    graph = helper.make_graph(
        [helper.make_node("Identity", ["images"], ["features"])],
        "dynamic_spatial_test",
        [image_input],
        [image_output],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, model_path)
    meta_path.write_text(json.dumps({
        "module": "test_dynamic_spatial",
        "input_hw": [8, 8],
        "class_names": ["identity"],
        "input": {"name": "images", "shape": ["batch", 3, "height", "width"]},
        "output": {"name": "features", "shape": ["batch", 3, "height", "width"], "layout": "identity"},
    }), encoding="utf-8")

    backend = OnnxBackend(
        model_path, meta_path, expected_module="test_dynamic_spatial",
        expected_input_hw=(8, 8), expected_classes=["identity"], provider="cpu",
    )
    batch = np.zeros((1, 3, 8, 8), dtype=np.float32)
    np.testing.assert_array_equal(backend.run(batch), batch)


def test_short_motorcycle_read_requires_complete_independent_rows(monkeypatch):
    recognizer = object.__new__(PlateRecognizer)
    by_row = iter([["48K1", "18L1", "30K1"], ["7579", "62195", "234"]])
    calls = []

    def decode(plates):
        calls.append([(img.shape[:2], layout) for img, layout in plates])
        texts = next(by_row) + next(by_row)
        assert len(texts) == len(plates)
        return [OcrDecodeResult(text, text, .99, .99, ()) for text in texts]

    monkeypatch.setattr(recognizer, "recognize_batch", decode)
    crops = [np.zeros((40, 60, 3), np.uint8) for _ in range(3)]
    assert recognizer.confirm_short_motorcycle_rows(
        crops, ["48K17579", "18L12195", "30K1234"]
    ) == [True, False, False]
    assert calls == [[((22, 60), "plate_1line")] * 6]


def test_onnx_backend_symbolic_dimensions_keep_strict_runtime_tensor_shape(tmp_path, monkeypatch):
    import json
    import sys
    from types import ModuleType, SimpleNamespace

    from edge_alpr.backend import OnnxBackend
    from edge_alpr.exceptions import ContractMismatchError

    class _Session:
        def get_inputs(self):
            return [SimpleNamespace(name="images", shape=["batch", 3, "height", "width"])]

        def get_outputs(self):
            return [SimpleNamespace(name="features", shape=["batch", 3, "height", "width"])]

        def run(self, _outputs, inputs):
            return [inputs["images"]]

    session = _Session()
    ort_stub = ModuleType("onnxruntime")
    ort_stub.get_available_providers = lambda: ["CPUExecutionProvider"]
    ort_stub.InferenceSession = lambda *_args, **_kwargs: session
    monkeypatch.setitem(sys.modules, "onnxruntime", ort_stub)

    model_path = tmp_path / "dynamic-spatial.onnx"
    meta_path = tmp_path / "dynamic-spatial.meta.json"
    model_path.write_bytes(b"mock ONNX artifact for the stub runtime")
    meta_path.write_text(json.dumps({
        "module": "test_dynamic_spatial",
        "input_hw": [8, 8],
        "class_names": ["identity"],
        "input": {"name": "images", "shape": ["batch", 3, "height", "width"]},
        "output": {"name": "features", "shape": ["batch", 3, "height", "width"], "layout": "identity"},
    }), encoding="utf-8")

    backend = OnnxBackend(model_path, meta_path, expected_input_hw=(8, 8), provider="cpu")
    batch = np.zeros((1, 3, 8, 8), dtype=np.float32)
    np.testing.assert_array_equal(backend.run(batch), batch)
    with pytest.raises(ContractMismatchError, match="batch shape"):
        backend.run(np.zeros((1, 3, 9, 8), dtype=np.float32))

