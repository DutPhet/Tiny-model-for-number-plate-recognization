"""Cắt ROI thân dưới từ khung nguồn gốc `frame_full` (§3.2D, §6.3)."""

from __future__ import annotations

import numpy as np


def extract_plate_search_roi(
    frame_full: np.ndarray,
    vehicle_box_xyxy: tuple[float, float, float, float],
    top_trim_ratio: float,
    pad_ratio: float,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Cắt ROI thân dưới trên `frame_full` (độ phân giải nguồn) và trả bản sao crop + (rx1, ry1, rx2, ry2).

    Hàm này là nguồn sự thật duy nhất dùng chung giữa suy luận và `scripts/make_m2_dataset.py` (§6.3).
    """
    h_img, w_img = frame_full.shape[:2]
    x1, y1, x2, y2 = vehicle_box_xyxy
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)

    trimmed_y1 = y1 + top_trim_ratio * bh
    pad_x = pad_ratio * bw
    pad_y = pad_ratio * bh

    rx1 = max(0, int(np.floor(x1 - pad_x)))
    ry1 = max(0, int(np.floor(trimmed_y1 - pad_y)))
    rx2 = min(w_img, int(np.ceil(x2 + pad_x)))
    ry2 = min(h_img, int(np.ceil(y2 + pad_y)))

    roi_bgr = frame_full[ry1:ry2, rx1:rx2].copy()
    return roi_bgr, (rx1, ry1, rx2, ry2)
