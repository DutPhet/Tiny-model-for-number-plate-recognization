"""Chuẩn bị ảnh đầu vào M3 theo layout (`plate_1line` / `plate_2line` unwrap Sobel-X) (§3.4B, §6.3).

Hàm ``ocr_preprocess`` được dùng chung cho cả serve và ``scripts/make_m3_dataset.py``
để đảm bảo đồng nhất train–serve (§3.4B).
"""

from __future__ import annotations

import cv2
import numpy as np

from edge_alpr.types import PlateLayout


def _resize_keep_aspect(img: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Resize giữ tỉ lệ về chiều cao ``target_h``, rộng ``min(target_w, round(target_h * w / h))``."""
    h, w = img.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError("plate_crop phải có kích thước dương")
    new_w = min(target_w, max(1, round(target_h * w / h)))
    interp = cv2.INTER_AREA if new_w < w else cv2.INTER_LINEAR
    return cv2.resize(img, (new_w, target_h), interpolation=interp)


def _pad_right(img: np.ndarray, target_w: int) -> np.ndarray:
    """Đệm phải bằng 0 để đạt chiều rộng ``target_w`` (quy ước PP-OCR, §3.4B)."""
    h, w = img.shape[:2]
    if w >= target_w:
        return img[:, :target_w]
    channels = img.shape[2] if img.ndim == 3 else 1
    if img.ndim == 3:
        pad = np.zeros((h, target_w - w, channels), dtype=img.dtype)
    else:
        pad = np.zeros((h, target_w - w), dtype=img.dtype)
    return np.concatenate([img, pad], axis=1)


def _prepare_1line(plate_crop: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """plate_1line: resize giữ tỉ lệ về cao 48, đệm phải bằng 0 (§3.4B)."""
    resized = _resize_keep_aspect(plate_crop, target_h, target_w)
    return _pad_right(resized, target_w)


def _find_split_y(plate_crop: np.ndarray, band_low: float, band_high: float) -> int:
    """Tìm y_split = argmin năng lượng Sobel-X trung bình trong dải [band_low*h, band_high*h] (§3.4B)."""
    gray = plate_crop if plate_crop.ndim == 2 else cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    sobel_x = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    row_energy = sobel_x.mean(axis=1)

    y_lo = max(0, int(np.floor(band_low * h)))
    y_hi = min(h - 1, int(np.floor(band_high * h)))
    if y_lo > y_hi:
        return h // 2

    band = row_energy[y_lo : y_hi + 1]
    return int(y_lo + np.argmin(band))


def _prepare_2line(
    plate_crop: np.ndarray,
    target_h: int,
    target_w: int,
    band: tuple[float, float],
    overlap_px: int,
) -> np.ndarray:
    """plate_2line unwrap: Sobel-X split → resize mỗi nửa về (48, W_rec/2) INTER_CUBIC → ghép ngang (§3.4B)."""
    h, w = plate_crop.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError("plate_crop phải có kích thước dương")

    y_split = _find_split_y(plate_crop, band[0], band[1])

    top = plate_crop[0 : min(h, y_split + overlap_px)]
    bottom = plate_crop[max(0, y_split - overlap_px) : h]

    half_w = target_w // 2
    if top.shape[0] <= 0 or top.shape[1] <= 0:
        top_resized = np.zeros((target_h, half_w) + plate_crop.shape[2:], dtype=plate_crop.dtype)
    else:
        top_resized = cv2.resize(top, (half_w, target_h), interpolation=cv2.INTER_CUBIC)

    if bottom.shape[0] <= 0 or bottom.shape[1] <= 0:
        bottom_resized = np.zeros((target_h, half_w) + plate_crop.shape[2:], dtype=plate_crop.dtype)
    else:
        bottom_resized = cv2.resize(bottom, (half_w, target_h), interpolation=cv2.INTER_CUBIC)

    return np.concatenate([top_resized, bottom_resized], axis=1)


def ocr_preprocess(
    plate_crop_bgr: np.ndarray,
    layout: PlateLayout,
    *,
    rec_image_hw: tuple[int, int] = (48, 224),
    split_band: tuple[float, float] = (0.40, 0.62),
    split_overlap_px: int = 2,
) -> np.ndarray:
    """Chuẩn bị ảnh ``(48, W_rec, 3)`` cho M3; dùng chung cho serve và ``scripts/make_m3_dataset.py`` (§3.4B, §6.3).

    Parameters
    ----------
    plate_crop_bgr : ndarray
        Ảnh crop biển số BGR (độ phân giải nguồn).
    layout : ``"plate_1line"`` | ``"plate_2line"``
        Lớp layout do M2 phát hiện.
    rec_image_hw : tuple[int, int]
        ``(H_rec, W_rec)`` đọc từ sidecar ``rec_image_shape`` (mặc định ``(48, 224)``).
    split_band : tuple[float, float]
        Dải tìm ``y_split`` cho ``plate_2line`` (§3.4B).
    split_overlap_px : int
        Số pixel chồng lấp khi cắt nửa trên/dưới.

    Returns
    -------
    ndarray
        Ảnh BGR ``(target_h, target_w, 3)`` đã chuẩn bị.
    """
    if plate_crop_bgr is None or plate_crop_bgr.size == 0:
        raise ValueError("plate_crop_bgr không được rỗng")

    target_h, target_w = int(rec_image_hw[0]), int(rec_image_hw[1])

    if layout == "plate_1line":
        return _prepare_1line(plate_crop_bgr, target_h, target_w)
    elif layout == "plate_2line":
        return _prepare_2line(plate_crop_bgr, target_h, target_w, split_band, split_overlap_px)
    else:
        raise ValueError(f"layout không hợp lệ: {layout!r}")
