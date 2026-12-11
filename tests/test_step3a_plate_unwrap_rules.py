"""Synthetic tests for OCR plate preprocessing and Vietnamese plate rules."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from edge_alpr.plate.rules import (
    PlateValidationResult,
    format_plate_display,
    is_valid_vn_plate,
    normalize_plate_text,
    validate_vn_plate,
)
from edge_alpr.plate.unwrap import (
    compute_plate_sharpness,
    prepare_ocr_image,
    unwrap_two_line_plate,
)


_ROOT = Path(__file__).resolve().parents[1]


def _rules() -> dict:
    return yaml.safe_load((_ROOT / "configs" / "plate_rules.yaml").read_text(encoding="utf-8"))


def _two_line_plate() -> np.ndarray:
    height, width = 60, 120
    gray = np.full((height, width), 120, dtype=np.uint8)
    x_pattern = np.tile(np.asarray([0, 0, 1, 1], dtype=np.uint8), width // 4)
    texture = (x_pattern * 170 + 40).astype(np.uint8)
    gray[6:24] = texture
    gray[37:56] = 255 - texture
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


@pytest.mark.parametrize("tilt", [-22, 0, 22])
def test_neutral_plate_deskew_ignores_red_background(tilt):
    from edge_alpr.plate.unwrap import _deskew_plate

    frame = np.full((100, 120, 3), (5, 12, 190), np.uint8)
    cv2.rectangle(frame, (24, 30), (96, 70), (220, 220, 220), -1)
    for y in (43, 61):
        cv2.putText(frame, "5874", (37, y), cv2.FONT_HERSHEY_SIMPLEX, .4, (35, 35, 35), 1)
    tilted = cv2.warpAffine(frame, cv2.getRotationMatrix2D((60, 50), -tilt, 1.0), (120, 100))
    _, angle = _deskew_plate(tilted)
    assert angle == pytest.approx(tilt, abs=2)


def test_unwrap_two_line_plate_and_prepare_ocr_tensor() -> None:
    plate = _two_line_plate()
    unwrapped, y_split = unwrap_two_line_plate(plate)
    assert int(0.40 * plate.shape[0]) <= y_split <= int(0.62 * plate.shape[0])
    assert unwrapped.shape == (48, 224, 3)
    assert unwrapped.dtype == np.uint8

    prepared = prepare_ocr_image(plate, "plate_2line")
    assert prepared.shape == (3, 48, 224)
    assert prepared.dtype == np.float32
    assert prepared.flags.c_contiguous


def test_one_line_ocr_image_pads_right_with_normalized_zero() -> None:
    plate = np.full((48, 100, 3), 123, dtype=np.uint8)
    prepared = prepare_ocr_image(plate, "plate_1line")
    assert prepared.shape == (3, 48, 224)
    assert prepared.dtype == np.float32 and prepared.flags.c_contiguous
    np.testing.assert_array_equal(prepared[:, :, 100:], 0.0)
    assert np.all(prepared[:, :, :100] != 0.0)


def test_plate_sharpness_uses_normalized_laplacian_and_rejects_tiny_crops() -> None:
    checker = (np.indices((48, 100)).sum(axis=0) % 2 * 255).astype(np.uint8)
    sharp = cv2.cvtColor(checker, cv2.COLOR_GRAY2BGR)
    blurred = cv2.GaussianBlur(sharp, (9, 9), sigmaX=2.0)
    assert compute_plate_sharpness(sharp) > compute_plate_sharpness(blurred) * 10.0
    assert compute_plate_sharpness(np.zeros((7, 15, 3), dtype=np.uint8)) == 0.0
    assert compute_plate_sharpness(np.empty((0, 0, 3), dtype=np.uint8)) == 0.0


@pytest.mark.parametrize(
    ("raw", "vehicle_class"),
    [
        ("30K-123.45", "car"),
        ("51F1234", "car"),
        ("29-AB 123.45", "motorcycle"),
        ("29B112345", "motorcycle"),
        ("29MĐ11234", "motorcycle"),
    ],
)
def test_vietnamese_plate_valid_formats(raw: str, vehicle_class: str) -> None:
    result = validate_vn_plate(raw, _rules(), vehicle_class)
    assert isinstance(result, PlateValidationResult)
    assert result.valid
    assert result.rejected_reason is None
    assert is_valid_vn_plate(raw, _rules())


@pytest.mark.parametrize(
    "raw",
    ["LM310P8", "0110410", "29AB123456", "30I12345", "30O12345", "30W12345"],
)
def test_invalid_templates_and_forbidden_characters_are_rejected(raw: str) -> None:
    result = validate_vn_plate(raw, _rules())
    assert not result.valid
    assert result.rejected_reason == "no_template"
    assert not result.unsupported_format


@pytest.mark.parametrize(
    "raw",
    [
        "80441NG02", "80NG44102",
        "80441NN02", "80NN44102",
        "80441CV02", "80CV44102",
        "80441QT02", "80QT44102",
    ],
)
def test_foreign_series_in_both_orders_precede_character_gates(raw: str) -> None:
    result = validate_vn_plate(raw, _rules())
    assert result.rejected_reason == "unsupported_format"
    assert result.unsupported_format
    assert not result.valid


def test_foreign_pattern_does_not_misclassify_a_valid_letter_sequence() -> None:
    result = validate_vn_plate("80441S02", _rules())
    assert result.rejected_reason != "unsupported_format"


def test_province_modes_and_md_class_prior_shapes() -> None:
    rules = _rules()
    warn = validate_vn_plate("10A12345", rules, "car")
    assert warn.valid and not warn.province_known

    strict_rules = {**rules, "province_check": "strict"}
    strict = validate_vn_plate("10A12345", strict_rules, "car")
    assert not strict.valid
    assert strict.rejected_reason == "province_unknown"
    assert not strict.province_known

    off = validate_vn_plate("10A12345", {**rules, "province_check": "off"}, "car")
    assert off.valid and off.province_known

    md_car = validate_vn_plate("29MD11234", rules, "car")
    assert md_car.shapes == ("MOTO_OLD",)
    assert not md_car.prior_match
    for vehicle_class in ("motorcycle",):
        result = validate_vn_plate("29MD11234", rules, vehicle_class)
        assert result.prior_match
    assert normalize_plate_text("29MĐ11234") == "29MD11234"


@pytest.mark.parametrize(
    ("clean", "vehicle_class", "expected"),
    [
        ("30K12345", "car", "30K-123.45"),
        ("51F1234", "car", "51F-1234"),
        ("29AB12345", "motorcycle", "29-AB 123.45"),
        ("29AB1234", "motorcycle", "29-AB 1234"),
        ("30LD12345", "car", "30LD-123.45"),
        ("30DA1234", "car", "30DA-1234"),
        ("29B112345", "car", "29-B1 123.45"),
        ("29B11234", "motorcycle", "29-B1 1234"),
        ("29B11234", "car", "29B-112.34"),
        ("29B11234", "truck", "29B-112.34"),
    ],
)
def test_plate_display_formats_by_shape_and_vehicle_class(
    clean: str, vehicle_class: str, expected: str
) -> None:
    assert format_plate_display(clean, vehicle_class) == expected


@pytest.mark.parametrize("vehicle_class", [None, "motorcycle", "car", "bus"])
def test_md_display_is_always_motorcycle_old_format(vehicle_class: str | None) -> None:
    assert format_plate_display("29MD11234", vehicle_class) == "29-MD1 1234"
    assert format_plate_display("29MD112345", vehicle_class) == "29-MD1 123.45"
