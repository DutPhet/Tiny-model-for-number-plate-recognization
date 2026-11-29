"""Luồng thu khung hình (`queue_size = 1` cho nguồn trực tiếp; đọc mọi khung với video tệp) (§1.5, §4.2)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class CapturedFrame:
    """Khung hình thu được kèm chỉ số và dấu thời gian chuẩn (§1.5)."""

    frame_idx: int
    timestamp_sec: float
    frame_bgr: np.ndarray


class FrameCapture:
    """Trình đọc nguồn video/camera/ảnh với chính sách bỏ khung cũ ở nguồn trực tiếp (§1.5)."""

    def __init__(self, source: str, queue_size: int = 1, max_decode_errors: int = 30) -> None:
        self.source = source
        self.queue_size = queue_size
        self.max_decode_errors = max_decode_errors
        self.dropped_frames: int = 0
        self.decode_errors: int = 0

    def is_single_image(self) -> bool:
        """Nhận diện chế độ ảnh đơn (.jpg/.png) (§4.3)."""
        lower = self.source.lower()
        return lower.endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))

    def read(self) -> CapturedFrame | None:
        """Lấy khung hình kế tiếp hoặc `None` khi kết thúc nguồn (§1.5, §4.2)."""
        raise NotImplementedError("Cài đặt FrameCapture.read theo §1.5")

    def close(self) -> None:
        """Đóng nguồn thu khung."""
        raise NotImplementedError("Cài đặt FrameCapture.close")
