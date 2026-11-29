"""Ước lượng màu nền biển số (Otsu trên kênh V) & ánh xạ loại hình sử dụng (§3.3).

Quy đổi ngưỡng: đặc tả ghi H ∈ [0°, 360°), S, V ∈ [0, 1].
OpenCV ``COLOR_BGR2HSV``: H ∈ [0, 179], S, V ∈ [0, 255].
Quy đổi: H_cv = H_spec / 2;  S_cv = S_spec * 255;  V_cv = V_spec * 255.
Vòng cung đỏ 345°–360° ∪ 0°–15° → H_cv ∈ [172.5, 180) ∪ [0, 7.5] (§3.3).
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from edge_alpr.types import USAGE_CATEGORY_MAP, PlateColor


def usage_category_from_color(color: PlateColor) -> str | None:
    """Ánh xạ ``white -> DS``, ``yellow -> KD``, ``blue -> CQ``, ``red -> QD``, ``unknown -> None`` (§3.3)."""
    return USAGE_CATEGORY_MAP.get(color)


class PlateColorEstimator:
    """Phân loại màu biển tức thời và gom đa số có trọng số theo sharpness trên track (§3.3)."""

    def __init__(self, cfg_color: dict[str, Any]) -> None:
        self.cfg_color = cfg_color
        # Cache ngưỡng quy đổi sang OpenCV scale
        self._white_s_max = float(cfg_color.get("white_s_max", 0.20)) * 255.0
        self._white_v_min = float(cfg_color.get("white_v_min", 0.55)) * 255.0
        self._yellow_h = tuple(float(v) / 2.0 for v in cfg_color.get("yellow_h", [30.0, 70.0]))
        self._yellow_s_min = float(cfg_color.get("yellow_s_min", 0.35)) * 255.0
        self._blue_h = tuple(float(v) / 2.0 for v in cfg_color.get("blue_h", [200.0, 250.0]))
        self._blue_s_min = float(cfg_color.get("blue_s_min", 0.35)) * 255.0
        raw_red_h = cfg_color.get("red_h", [[345.0, 360.0], [0.0, 15.0]])
        self._red_h_ranges = [(float(r[0]) / 2.0, float(r[1]) / 2.0) for r in raw_red_h]
        self._red_s_min = float(cfg_color.get("red_s_min", 0.45)) * 255.0
        self._dark_v_max = float(cfg_color.get("dark_v_max", 0.25)) * 255.0
        self._min_samples = int(cfg_color.get("min_samples", 3))
        self._min_samples_single_shot = int(cfg_color.get("min_samples_single_shot", 1))
        # Lưu lịch sử trên track: {track_id: [(color, sharpness), ...]}
        self._track_history: dict[int, list[tuple[PlateColor, float]]] = {}

    def estimate_crop(self, plate_crop_bgr: np.ndarray) -> PlateColor:
        """Ước lượng màu nền từ một crop biển số (§3.3).

        Tách ký tự bằng Otsu trên kênh V, lấy trung vị HSV của cụm nền (đa số).
        """
        if plate_crop_bgr is None or plate_crop_bgr.size == 0:
            return "unknown"
        if plate_crop_bgr.ndim == 2:
            # Grayscale — không đủ thông tin màu
            return "unknown"

        hsv = cv2.cvtColor(plate_crop_bgr, cv2.COLOR_BGR2HSV)
        v_channel = hsv[:, :, 2]
        v_mean = float(v_channel.mean())

        # Night/IR rejection uses the mean crop brightness, independent of
        # which Otsu cluster is later selected as the plate background.
        if v_mean < self._dark_v_max:
            return "unknown"

        # Otsu trên kênh V để tách ký tự (foreground) khỏi nền
        _, mask = cv2.threshold(v_channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Cụm đa số = nền (pixels nhiều hơn)
        fg_count = int(np.count_nonzero(mask))
        bg_count = int(mask.size - fg_count)
        if bg_count == 0 and fg_count == 0:
            return "unknown"
        # mask == 255 → foreground (sáng); mask == 0 → background (tối)
        # Nền là cụm đa số
        if bg_count >= fg_count:
            bg_pixels = hsv[mask == 0]
        else:
            bg_pixels = hsv[mask == 255]

        if len(bg_pixels) == 0:
            return "unknown"

        h_med = float(np.median(bg_pixels[:, 0]))
        s_med = float(np.median(bg_pixels[:, 1]))
        v_med = float(np.median(bg_pixels[:, 2]))

        # White: S < 0.20 và V > 0.55 (§3.3)
        if s_med < self._white_s_max and v_med > self._white_v_min:
            return "white"

        # Yellow: H ∈ [30°, 70°], S ≥ 0.35 (§3.3)
        if self._yellow_h[0] <= h_med <= self._yellow_h[1] and s_med >= self._yellow_s_min:
            return "yellow"

        # Blue: H ∈ [200°, 250°], S ≥ 0.35 (§3.3)
        if self._blue_h[0] <= h_med <= self._blue_h[1] and s_med >= self._blue_s_min:
            return "blue"

        # Red: H ∈ [345°, 360°) ∪ [0°, 15°], S ≥ 0.45 (§3.3)
        # OpenCV: [172.5, 180) ∪ [0, 7.5]
        is_red_h = any(lo <= h_med < hi for lo, hi in self._red_h_ranges)
        if is_red_h and s_med >= self._red_s_min:
            return "red"

        return "unknown"

    def update_track(
        self,
        track_id: int,
        color: PlateColor,
        sharpness: float,
    ) -> None:
        """Ghi nhận mẫu màu cho track để gom đa số có trọng số (§3.3)."""
        if track_id not in self._track_history:
            self._track_history[track_id] = []
        self._track_history[track_id].append((color, float(sharpness)))

    def track_color(self, track_id: int, *, single_shot: bool = False) -> PlateColor:
        """Trả màu đa số có trọng số sharpness trên ≥ min_samples mẫu != unknown (§3.3)."""
        history = self._track_history.get(track_id, [])
        min_s = self._min_samples_single_shot if single_shot else self._min_samples
        # Lọc bỏ unknown
        valid = [(c, s) for c, s in history if c != "unknown"]
        if len(valid) < min_s:
            return "unknown"
        # Gom trọng số theo sharpness
        weights: dict[str, float] = {}
        for color, sharpness in valid:
            weights[color] = weights.get(color, 0.0) + max(0.0, sharpness)
        if not weights:
            return "unknown"
        return max(weights, key=weights.get)  # type: ignore[arg-type]

    def on_track_removed(self, track_id: int) -> None:
        """Dọn lịch sử khi track bị hủy (§3.2C)."""
        self._track_history.pop(int(track_id), None)
