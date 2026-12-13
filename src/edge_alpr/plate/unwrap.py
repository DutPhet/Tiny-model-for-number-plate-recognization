"""Shared sharpness and OCR image preparation for Vietnamese license plates."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


def _target_shape(target_hw: tuple[int, int]) -> tuple[int, int]:
    if len(target_hw) != 2:
        raise ValueError("target_hw phải theo thứ tự (H, W)")
    target_h, target_w = int(target_hw[0]), int(target_hw[1])
    if target_h <= 0 or target_w <= 0:
        raise ValueError("target_hw phải có kích thước dương")
    return target_h, target_w


def _validate_plate_bgr(plate_bgr: np.ndarray) -> np.ndarray:
    plate = np.asarray(plate_bgr)
    if plate.ndim != 3 or plate.shape[2] != 3:
        raise ValueError("plate_bgr phải có shape (H, W, 3)")
    if plate.shape[0] <= 0 or plate.shape[1] <= 0:
        raise ValueError("plate_bgr không được rỗng")
    if plate.dtype != np.uint8:
        if not np.issubdtype(plate.dtype, np.number) or not np.isfinite(plate).all():
            raise ValueError("plate_bgr phải chứa giá trị số hữu hạn")
        plate = np.clip(plate, 0, 255).astype(np.uint8)
    return plate


def _normalization_vector(value: Any, name: str) -> np.ndarray:
    values = np.asarray(value, dtype=np.float32)
    if values.ndim == 0:
        values = np.repeat(values.reshape(1), 3)
    if values.shape != (3,) or not np.isfinite(values).all():
        raise ValueError(f"{name} phải là số hữu hạn hoặc ba số")
    if name == "std" and np.any(values == 0.0):
        raise ValueError("std không được bằng 0")
    return values.reshape(1, 1, 3)


def compute_plate_sharpness(
    plate_bgr: np.ndarray,
    min_h: int = 8,
    min_w: int = 16,
    norm_h: int = 48,
) -> float:
    """Return Laplacian variance after resizing the gray crop to ``norm_h``."""
    if plate_bgr is None:
        return 0.0
    plate = np.asarray(plate_bgr)
    if plate.size == 0 or plate.ndim not in (2, 3):
        return 0.0
    height, width = plate.shape[:2]
    if height < int(min_h) or width < int(min_w) or int(norm_h) <= 0:
        return 0.0
    if plate.ndim == 3:
        if plate.shape[2] != 3:
            return 0.0
        gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    else:
        gray = plate
    norm_width = max(1, int(round(int(norm_h) * width / height)))
    interpolation = cv2.INTER_AREA if height > int(norm_h) else cv2.INTER_LINEAR
    gray_norm = cv2.resize(gray, (norm_width, int(norm_h)), interpolation=interpolation)
    return float(cv2.Laplacian(gray_norm, cv2.CV_64F).var())


def _deskew_plate(plate: np.ndarray) -> tuple[np.ndarray, float]:
    """Find a bright, nearly rectangular plate face before rotating its text rows."""
    height, width = plate.shape[:2]
    if min(height, width) < 12:
        return plate, 0.0
    scale = min(1.0, 160 / max(height, width))
    small = cv2.resize(plate, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else plate
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    value = hsv[:, :, 2]
    # Otsu adapts to night exposures. Exclude saturated tail lights before
    # estimating orientation, and close small gaps from the dark characters.
    neutral = hsv[:, :, 1] < 100
    if np.count_nonzero(neutral) < 24:
        return plate, 0.0
    threshold, _ = cv2.threshold(value[neutral], 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    mask = np.uint8(neutral & (value >= max(65, threshold + 8))) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    sh, sw = mask.shape
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        area = cv2.contourArea(contour)
        if area < 0.13 * sw * sh:
            break
        rect = cv2.minAreaRect(contour)
        (cx, cy), (rw, rh), angle = rect
        if min(rw, rh) <= 0 or not (0.22 * sw <= cx <= 0.78 * sw and 0.22 * sh <= cy <= 0.78 * sh):
            continue
        if rw < rh:
            rw, rh = rh, rw
            angle += 90
        angle = (angle + 90) % 180 - 90
        hull = cv2.convexHull(contour)
        quad = cv2.approxPolyDP(hull, 0.035 * cv2.arcLength(hull, True), True)
        if (len(quad) != 4 or cv2.contourArea(quad) < 0.71 * rw * rh
                or area < 0.42 * rw * rh or not 1.15 <= rw / rh <= 2.65 or abs(angle) > 40):
            continue
        if abs(angle) < 2:
            return plate, 0.0
        angle = float(np.clip(angle, -28, 28))
        corners = quad.reshape(-1, 2).astype(np.float32) / scale
        matrix = cv2.getRotationMatrix2D((cx / scale, cy / scale), angle, 1)
        rotated = cv2.transform(corners[None], matrix)[0]
        # A padded destination around the plate retains corners even when the
        # source crop touches an edge. Keep warp cost proportional to plate area.
        margin = max(2, round(rh / scale * 0.07))
        lo = np.floor(rotated.min(axis=0)).astype(int) - margin
        hi = np.ceil(rotated.max(axis=0)).astype(int) + margin + 1
        matrix[:, 2] -= lo
        aligned = cv2.warpAffine(plate, matrix, tuple(map(int, hi - lo)), flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114))
        return aligned, angle
    return plate, 0.0


def unwrap_two_line_plate(
    plate_bgr: np.ndarray,
    target_hw: tuple[int, int] = (48, 224),
    split_band: tuple[float, float] = (0.40, 0.62),
    overlap_px: int = 2,
    gap_px: int | None = None,
) -> tuple[np.ndarray, int]:
    """Deskew a two-row plate, split at its horizontal gutter, and join rows."""
    plate = _validate_plate_bgr(plate_bgr)
    height, width = plate.shape[:2]
    if height < 4 or width < 4:
        raise ValueError("plate_bgr phải có H >= 4 và W >= 4")
    target_h, target_w = _target_shape(target_hw)
    if target_w % 2 != 0:
        raise ValueError("target_w phải là số chẵn để ghép hai nửa")
    if len(split_band) != 2:
        raise ValueError("split_band phải gồm (low, high)")
    low, high = float(split_band[0]), float(split_band[1])
    if not math.isfinite(low) or not math.isfinite(high) or low > high:
        raise ValueError("split_band phải hữu hạn và low <= high")
    overlap = int(overlap_px)
    if overlap < 0:
        raise ValueError("overlap_px không được âm")

    plate, _ = _deskew_plate(plate)
    height = plate.shape[0]
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    row_energy = np.mean(np.abs(sobel_x), axis=1)
    y_start = int(np.clip(int(height * low), 1, height - 2))
    y_end = int(np.clip(int(height * high), 1, height - 2))
    y_end = max(y_start, y_end)
    y_split = y_start + int(np.argmin(row_energy[y_start : y_end + 1]))

    top = plate[0 : min(height, y_split + overlap), :]
    bottom = plate[max(0, y_split - overlap) : height, :]
    # PP-OCRv5 uses a gray row separator. The LPRNet 24x94 adapter joins the
    # two row crops edge-to-edge under its fixed-width input contract.
    default_gaps = {(48, 224): 10}
    gap = default_gaps.get((target_h, target_w), 0) if gap_px is None else int(gap_px)
    if not 0 <= gap <= target_w - 2:
        raise ValueError("gap_px phải chừa ít nhất 1 pixel cho mỗi dòng")
    half_width = (target_w - gap) // 2
    top_resized = cv2.resize(top, (half_width, target_h), interpolation=cv2.INTER_CUBIC)
    bottom_width = target_w - gap - half_width
    bottom_resized = cv2.resize(bottom, (bottom_width, target_h), interpolation=cv2.INTER_CUBIC)

    gutter_color = np.full(3, 114, dtype=np.uint8)
    separator = np.broadcast_to(gutter_color.reshape(1, 1, 3), (target_h, gap, 3)).copy()

    unwrapped = np.concatenate((top_resized, separator, bottom_resized), axis=1)
    return np.ascontiguousarray(unwrapped, dtype=np.uint8), int(y_split)


def prepare_ocr_image(
    plate_bgr: np.ndarray,
    layout: str,
    target_hw: tuple[int, int] = (48, 224),
    split_band: tuple[float, float] = (0.40, 0.62),
    overlap_px: int = 2,
    mean: Any = 0.5,
    std: Any = 0.5,
    resize_mode: str = "pad_right",
    color_order: str = "BGR",
    scale: float = 1.0 / 255.0,
    gap_px: int | None = None,
) -> np.ndarray:
    """Prepare BGR/RGB, normalized, contiguous CHW float32 input for the OCR model."""
    if layout not in {"plate_1line", "plate_2line"}:
        raise ValueError(f"layout không hợp lệ: {layout!r}")
    if resize_mode not in {"pad_right", "stretch"}:
        raise ValueError("resize_mode phải là 'pad_right' hoặc 'stretch'")
    if color_order not in {"RGB", "BGR"}:
        raise ValueError("color_order phải là 'RGB' hoặc 'BGR'")
    target_h, target_w = _target_shape(target_hw)
    scale_value = float(scale)
    if not math.isfinite(scale_value) or scale_value <= 0.0:
        raise ValueError("scale phải là số hữu hạn dương")
    mean_value = _normalization_vector(mean, "mean")
    std_value = _normalization_vector(std, "std")
    plate = _validate_plate_bgr(plate_bgr)

    if layout == "plate_2line":
        prepared_bgr, _ = unwrap_two_line_plate(
            plate,
            target_hw=(target_h, target_w),
            split_band=split_band,
            overlap_px=overlap_px,
            gap_px=gap_px,
        )
    else:
        height, width = plate.shape[:2]
        if resize_mode == "stretch":
            interpolation = (
                cv2.INTER_CUBIC
                if target_h > height or target_w > width
                else cv2.INTER_AREA
            )
            resized = cv2.resize(plate, (target_w, target_h), interpolation=interpolation)
            new_width = target_w
        else:
            new_width = min(target_w, max(1, int(round(target_h * width / height))))
            interpolation = cv2.INTER_CUBIC if target_h > height else cv2.INTER_AREA
            resized = cv2.resize(plate, (new_width, target_h), interpolation=interpolation)
        model_image = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB) if color_order == "RGB" else resized
        scaled = (
            model_image.astype(np.float32) / np.float32(255.0)
            if scale_value == 1.0 / 255.0
            else model_image.astype(np.float32) * np.float32(scale_value)
        )
        normalized = (scaled - mean_value) / std_value
        chw = normalized.transpose(2, 0, 1)
        output = np.zeros((3, target_h, target_w), dtype=np.float32)
        output[:, :, :new_width] = chw
        return np.ascontiguousarray(output, dtype=np.float32)

    model_image = (
        cv2.cvtColor(prepared_bgr, cv2.COLOR_BGR2RGB)
        if color_order == "RGB"
        else prepared_bgr
    )
    scaled = (
        model_image.astype(np.float32) / np.float32(255.0)
        if scale_value == 1.0 / 255.0
        else model_image.astype(np.float32) * np.float32(scale_value)
    )
    normalized = (scaled - mean_value) / std_value
    chw = normalized.transpose(2, 0, 1)
    return np.ascontiguousarray(chw, dtype=np.float32)


__all__ = [
    "compute_plate_sharpness",
    "prepare_ocr_image",
    "unwrap_two_line_plate",
]