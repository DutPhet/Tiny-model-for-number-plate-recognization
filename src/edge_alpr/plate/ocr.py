"""M3 — Nhận dạng ký tự biển số bằng PP-OCRv5 (`latin_PP-OCRv5_mobile_rec`, CTC) (§3.4A, §3.4C)."""

from __future__ import annotations

from typing import Any

import numpy as np

from edge_alpr.contracts import ModelMeta
from edge_alpr.inference.backend import InferenceBackend


class PlateOcrRecognizer:
    """Nhận dạng chuỗi biển số theo lô `B <= K`, giải mã CTC FP32 (`greedy` / `beam_regex`) (§3.4A, §3.4C)."""

    def __init__(self, backend: InferenceBackend, meta: ModelMeta, cfg_m3: dict[str, Any]) -> None:
        self.backend = backend
        self.meta = meta
        self.cfg_m3 = cfg_m3

    def recognize_batch(
        self, prepared_images: list[np.ndarray]
    ) -> list[tuple[str, float, float]]:
        """Trả danh sách `(raw_text, ocr_conf_mean, ocr_conf_min)` cho từng crop trong lô (§3.4C)."""
        raise NotImplementedError("Cài đặt suy luận lô M3 và giải mã CTC theo sidecar output.layout (§3.4C)")
