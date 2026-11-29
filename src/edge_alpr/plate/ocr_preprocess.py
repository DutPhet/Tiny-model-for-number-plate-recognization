"""Chuẩn bị ảnh đầu vào M3 theo layout (`plate_1line` / `plate_2line` unwrap Sobel-X) (§3.4B, §6.3)."""

from __future__ import annotations

import numpy as np

from edge_alpr.types import PlateLayout


def ocr_preprocess(
    plate_crop_bgr: np.ndarray,
    layout: PlateLayout,
    *,
    rec_image_hw: tuple[int, int] = (48, 224),
    split_band: tuple[float, float] = (0.40, 0.62),
    split_overlap_px: int = 2,
) -> np.ndarray:
    """Chuẩn bị ảnh `(48, W_rec, 3)` cho M3; dùng chung cho serve và `scripts/make_m3_dataset.py` (§3.4B, §6.3)."""
    raise NotImplementedError("Cài đặt ocr_preprocess cho plate_1line và unwrap Sobel-X plate_2line (§3.4B)")
