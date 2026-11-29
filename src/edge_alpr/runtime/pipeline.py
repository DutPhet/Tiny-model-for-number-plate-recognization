"""Pipeline chính điều phối vòng chính, áp `PlateObservation`, chế độ ảnh đơn và CLI (§1.5, §4.3, §5.1)."""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np

from edge_alpr.config import AlprConfig
from edge_alpr.types import FrameAlprResult


class AlprPipeline:
    """Điều phối 2 tầng bất đồng bộ (video/stream) và chế độ đồng bộ ảnh đơn (§1.2, §4.3)."""

    def __init__(self, config: AlprConfig) -> None:
        self.config = config

    def process_frame(self, frame_bgr: np.ndarray, frame_idx: int, timestamp_sec: float) -> FrameAlprResult:
        """Xử lý một khung hình video/luồng theo §1.5 và §5.1."""
        raise NotImplementedError("Cài đặt AlprPipeline.process_frame theo §1.5, §3.3, §5.1")

    def process_single_image(self, image_bgr: np.ndarray) -> FrameAlprResult:
        """Xử lý ảnh đơn (bỏ tracker, đồng bộ tối đa `single_image_max_k`, không khóa) (§4.3)."""
        raise NotImplementedError("Cài đặt AlprPipeline.process_single_image theo §4.3")


def run_cli_pipeline(args: argparse.Namespace, config: AlprConfig) -> int:
    """Điểm vào từ `cli.py` cho suy luận và `--bench` (§4.2, §8.5)."""
    raise NotImplementedError("Cài đặt run_cli_pipeline cho cli.py (§4.2)")
