"""Runtime-agnostic inference protocols and backend factory (§5.2, §8.2)."""

from __future__ import annotations

import importlib.util
import platform
from typing import Protocol, runtime_checkable

import numpy as np

from edge_alpr.contracts import ModelMeta
from edge_alpr.types import Detection, LetterboxInfo


@runtime_checkable
class InferenceBackend(Protocol):
    """Giao diện suy luận dùng chung cho M1/M2/M3 (§5.2)."""

    def load(self, artifact_path: str, meta: ModelMeta) -> None: ...
    def warmup(self, n: int) -> None: ...
    def run(self, batch: np.ndarray) -> np.ndarray: ...
    def close(self) -> None: ...


@runtime_checkable
class Detector(Protocol):
    """Giao diện detector. `decode` phải từ chối output layout không hỗ trợ."""

    def preprocess(self, frame_full: np.ndarray) -> tuple[np.ndarray, LetterboxInfo]: ...
    def decode(self, raw: np.ndarray, lb: LetterboxInfo) -> list[Detection]: ...


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def create_backend(backend_name: str) -> InferenceBackend:
    """Tạo backend theo tên mà không import SDK phần cứng khi nạp package.

    `auto` chọn TensorRT trên môi trường Jetson, RKNN trên RK3588 có runtime,
    và ONNX Runtime ở các máy phát triển/CPU còn lại. Provider CUDA cho ORT
    được chọn sau khi tạo session nếu CUDA EP hiện diện.
    """
    name = str(backend_name).strip().lower()
    if name == "auto":
        machine = platform.machine().lower()
        if "aarch64" in machine and _has_module("tensorrt"):
            name = "trt"
        elif "aarch64" in machine and _has_module("rknnlite"):
            name = "rknn"
        else:
            name = "onnx"

    if name in {"onnx", "onnxruntime", "onnx_runtime"}:
        from edge_alpr.inference.onnxrt import OnnxRuntimeBackend

        return OnnxRuntimeBackend()
    if name in {"trt", "tensorrt"}:
        from edge_alpr.inference.trt import TensorRTBackend

        return TensorRTBackend()
    if name in {"rknn", "rknn-lite"}:
        from edge_alpr.inference.rknn import RKNNBackend

        return RKNNBackend()
    raise ValueError(f"Backend không được hỗ trợ: {backend_name!r}; chọn auto/trt/rknn/onnx")
