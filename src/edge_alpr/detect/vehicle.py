"""M1 — Phát hiện và phân loại sáu lớp phương tiện bằng YOLO11n (§3.1)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from edge_alpr.contracts import ContractMismatchError, ModelMeta
from edge_alpr.inference.backend import InferenceBackend
from edge_alpr.postprocess import letterbox, postprocess_m1
from edge_alpr.types import Detection, LetterboxInfo, VEHICLE_CLASSES


_DTYPES: dict[str, np.dtype[Any]] = {
    "float16": np.dtype(np.float16),
    "float32": np.dtype(np.float32),
    "uint8": np.dtype(np.uint8),
    "int8": np.dtype(np.int8),
}


def _normalized_chw(image: np.ndarray, meta: ModelMeta) -> np.ndarray:
    cfg = meta.input
    dtype_name = str(cfg.get("dtype", "float32"))
    if dtype_name not in _DTYPES:
        raise ContractMismatchError(f"{meta.module}: input.dtype không hỗ trợ: {dtype_name!r}")
    values = image.astype(np.float32, copy=False) * float(cfg["scale"])
    mean = np.asarray(cfg["mean"], dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(cfg["std"], dtype=np.float32).reshape(1, 1, 3)
    values = (values - mean) / std
    chw = np.ascontiguousarray(values.transpose(2, 0, 1), dtype=_DTYPES[dtype_name])
    return chw


def _model_color(image_bgr: np.ndarray, meta: ModelMeta) -> np.ndarray:
    color_order = meta.input.get("color_order")
    if color_order == "RGB":
        if image_bgr.ndim == 2:
            return cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2RGB)
        return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    if color_order == "BGR":
        if image_bgr.ndim == 2:
            return cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
        if image_bgr.ndim == 3 and image_bgr.shape[2] == 3:
            return image_bgr
    raise ContractMismatchError(f"{meta.module}: input.color_order phải là RGB hoặc BGR")


class VehicleDetector:
    """Detector M1 cho tensor `(1, 10, 5040)` layout `yolo_cxcywh_cls`."""

    def __init__(self, backend: InferenceBackend, meta: ModelMeta, cfg: dict[str, Any]) -> None:
        self.backend = backend
        self.meta = meta
        self.cfg = cfg
        if meta.module != "m1_vehicle":
            raise ContractMismatchError(f"VehicleDetector cần module='m1_vehicle', nhận {meta.module!r}")
        if meta.output.get("layout") != "yolo_cxcywh_cls":
            raise ContractMismatchError(
                f"m1_vehicle: output.layout không được hỗ trợ: {meta.output.get('layout')!r}"
            )
        if meta.class_names != list(VEHICLE_CLASSES):
            raise ContractMismatchError(f"m1_vehicle: class_names phải theo thứ tự {VEHICLE_CLASSES}")
        if tuple(meta.input.get("shape", ())[-2:]) != (384, 640):
            raise ContractMismatchError("m1_vehicle: input.shape phải có HxW=(384, 640)")
        if int(meta.output.get("shape", [0, 0, 0])[1]) != 10 or int(
            meta.output.get("shape", [0, 0, 0])[2]
        ) != 5040:
            raise ContractMismatchError("m1_vehicle: output.shape phải là (1, 10, 5040)")

    def preprocess(self, frame_full: np.ndarray) -> tuple[np.ndarray, LetterboxInfo]:
        """Letterbox ảnh BGR, chuẩn hóa theo sidecar và trả tensor NCHW."""
        model_image = _model_color(frame_full, self.meta)
        boxed, info = letterbox(model_image, self.meta)
        tensor = _normalized_chw(boxed, self.meta)[None, ...]
        return tensor, info

    def decode(self, raw: np.ndarray, lb: LetterboxInfo) -> list[Detection]:
        """Giải mã vector hóa `(1, 10, 5040)` và gọi chuỗi Guardrail M1."""
        if self.meta.output.get("layout") != "yolo_cxcywh_cls":
            raise ContractMismatchError(
                f"m1_vehicle: output.layout không được hỗ trợ: {self.meta.output.get('layout')!r}"
            )
        output = np.asarray(raw)
        if output.shape != (1, 10, 5040):
            raise ContractMismatchError(
                f"m1_vehicle: đầu ra runtime phải là (1, 10, 5040), nhận {output.shape}"
            )
        return postprocess_m1(output, lb, self.cfg)

    def detect(self, frame_full: np.ndarray) -> list[Detection]:
        """Tiền xử lý, suy luận và giải mã một khung hình."""
        tensor, lb = self.preprocess(frame_full)
        return self.decode(self.backend.run(tensor), lb)
