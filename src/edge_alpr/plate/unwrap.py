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


def unwrap_two_line_plate(
    plate_bgr: np.ndarray,
    target_hw: tuple[int, int] = (48, 224),
    split_band: tuple[float, float] = (0.40, 0.62),
    overlap_px: int = 2,
) -> tuple[np.ndarray, int]:
    """Split a two-row plate at the lowest Sobel-X row energy and join rows."""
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

    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    row_energy = np.mean(np.abs(sobel_x), axis=1)
    y_start = int(np.clip(int(height * low), 1, height - 2))
    y_end = int(np.clip(int(height * high), 1, height - 2))
    y_end = max(y_start, y_end)
    y_split = y_start + int(np.argmin(row_energy[y_start : y_end + 1]))

    top = plate[0 : min(height, y_split + overlap), :]
    bottom = plate[max(0, y_split - overlap) : height, :]
    half_width = target_w // 2
    top_resized = cv2.resize(top, (half_width, target_h), interpolation=cv2.INTER_CUBIC)
    bottom_resized = cv2.resize(bottom, (half_width, target_h), interpolation=cv2.INTER_CUBIC)
    unwrapped = np.concatenate((top_resized, bottom_resized), axis=1)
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
    color_order: str = "RGB",
    scale: float = 1.0 / 255.0,
) -> np.ndarray:
    """Prepare RGB, normalized, contiguous CHW float32 input for the OCR model."""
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
