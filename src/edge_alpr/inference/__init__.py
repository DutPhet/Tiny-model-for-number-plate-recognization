"""Giao diện suy luận trừu tượng cho TensorRT, RKNN và ONNX Runtime (§5.2)."""

from edge_alpr.inference.backend import Detector, InferenceBackend, create_backend

__all__ = ["Detector", "InferenceBackend", "create_backend"]
