"""Hợp đồng hiển thị (Silent Anchor), hysteresis, chiếu lại khung biển & chống đè nhãn (§4.1)."""

from __future__ import annotations

from typing import Any

import numpy as np

from edge_alpr.types import FrameAlprResult


# Bảng màu BGR cố định (Phụ lục A.1, §4.1)
COLOR_LOCKED_BGR = (40, 200, 40)
COLOR_VOTING_BGR = (0, 200, 255)
COLOR_PLATE_ONLY_BGR = (180, 180, 180)
COLOR_PLATE_BOX_BGR = (255, 140, 0)
COLOR_DEBUG_BGR = (110, 110, 110)


def render_frame(
    frame_bgr: np.ndarray,
    result: FrameAlprResult,
    cfg: dict[str, Any],
    *,
    debug_draw_all: bool = False,
    blur_plates: bool = False,
) -> np.ndarray:
    """Vẽ khung kết quả theo hợp đồng hiển thị §4.1."""
    raise NotImplementedError("Cài đặt render_frame theo §4.1")
