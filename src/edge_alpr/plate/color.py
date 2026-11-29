"""Ước lượng màu nền biển số (Otsu trên kênh V) & ánh xạ loại hình sử dụng (`usage_category`) (§3.3)."""

from __future__ import annotations

from typing import Any

import numpy as np

from edge_alpr.types import USAGE_CATEGORY_MAP, PlateColor


def usage_category_from_color(color: PlateColor) -> str | None:
    """Ánh xạ `white -> DS`, `yellow -> KD`, `blue -> CQ`, `red -> QD`, `unknown -> None` (§3.3)."""
    return USAGE_CATEGORY_MAP.get(color)


class PlateColorEstimator:
    """Phân loại màu biển tức thời và gom đa số có trọng số theo sharpness trên track (§3.3)."""

    def __init__(self, cfg_color: dict[str, Any]) -> None:
        self.cfg_color = cfg_color

    def estimate_crop(self, plate_crop_bgr: np.ndarray) -> PlateColor:
        """Ước lượng màu nền từ một crop biển số (quy đổi ngưỡng H/2, S*255, V*255 cho OpenCV) (§3.3)."""
        raise NotImplementedError("Cài đặt ước lượng màu biển bằng Otsu + HSV theo §3.3")
