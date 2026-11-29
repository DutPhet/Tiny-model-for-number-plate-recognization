"""ONNX Runtime backend with CPU/CUDA execution providers (§5.2, §8.2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from edge_alpr.contracts import ContractMismatchError, ModelMeta


_ORT_DTYPES: dict[str, np.dtype[Any]] = {
    "tensor(float16)": np.dtype(np.float16),
    "tensor(float)": np.dtype(np.float32),
    "tensor(uint8)": np.dtype(np.uint8),
    "tensor(int8)": np.dtype(np.int8),
}


def _check_declared_shape(name: str, declared: Any, actual: Any) -> None:
    if not isinstance(declared, (list, tuple)) or len(declared) != len(actual):
        raise ContractMismatchError(
            f"ONNX {name} rank={len(actual)} không khớp ModelMeta shape={declared!r}"
        )
    for axis, (expected, found) in enumerate(zip(declared, actual)):
        # A symbolic dimension on either side is dynamic and therefore compatible.
        if isinstance(expected, (int, np.integer)) and isinstance(found, (int, np.integer)):
            if int(expected) != int(found):
                raise ContractMismatchError(
                    f"ONNX {name} shape[{axis}]={found} lệch ModelMeta={expected}"
                )


class OnnxRuntimeBackend:
    """Triển khai backend bằng `onnxruntime.InferenceSession`.

    SDK được import ở `load()` để việc import package không phụ thuộc ORT hoặc
    CUDA EP. CUDA được ưu tiên nếu session runtime cung cấp provider đó.
    """

    def __init__(self, providers: list[str] | None = None) -> None:
        self._requested_providers = providers
        self._ort: Any = None
        self._session: Any = None
        self._meta: ModelMeta | None = None
        self._input_name: str | None = None
        self._output_name: str | None = None
        self._input_dtype: np.dtype[Any] | None = None

    @property
    def providers(self) -> list[str]:
        if self._session is None:
            return []
        return list(self._session.get_providers())

    def load(self, artifact_path: str, meta: ModelMeta) -> None:
        self.close()
        path = Path(artifact_path)
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy ONNX artifact: {path}")
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "Backend ONNX cần gói onnxruntime (hoặc onnxruntime-gpu để dùng CUDA EP)"
            ) from exc

        available = list(ort.get_available_providers())
        if self._requested_providers is not None:
            providers = list(self._requested_providers)
            missing = [provider for provider in providers if provider not in available]
            if missing:
                raise RuntimeError(f"ONNX Runtime không có execution provider: {missing}")
        else:
            providers = []
            if "CUDAExecutionProvider" in available:
                providers.append("CUDAExecutionProvider")
            if "CPUExecutionProvider" in available:
                providers.append("CPUExecutionProvider")
            if not providers:
                providers = available
        if not providers:
            raise RuntimeError("ONNX Runtime không tìm thấy execution provider khả dụng")

        try:
            session = ort.InferenceSession(str(path), providers=providers)
            input_name = str(meta.input["name"])
            output_name = str(meta.output["name"])
            inputs = {node.name: node for node in session.get_inputs()}
            outputs = {node.name: node for node in session.get_outputs()}
            if input_name not in inputs:
                raise ContractMismatchError(
                    f"{meta.module}: input {input_name!r} từ sidecar không có trong ONNX {sorted(inputs)}"
                )
            if output_name not in outputs:
                raise ContractMismatchError(
                    f"{meta.module}: output {output_name!r} từ sidecar không có trong ONNX {sorted(outputs)}"
                )
            input_node, output_node = inputs[input_name], outputs[output_name]
            _check_declared_shape("input", meta.input["shape"], input_node.shape)
            _check_declared_shape("output", meta.output["shape"], output_node.shape)
            if input_node.type not in _ORT_DTYPES:
                raise ContractMismatchError(
                    f"{meta.module}: kiểu input ONNX không hỗ trợ: {input_node.type!r}"
                )
            declared_dtype = str(meta.input["dtype"])
            actual_dtype = _ORT_DTYPES[input_node.type]
            if np.dtype(declared_dtype) != actual_dtype:
                raise ContractMismatchError(
                    f"{meta.module}: input dtype ONNX={actual_dtype}, ModelMeta={declared_dtype}"
                )
        except ContractMismatchError:
            raise
        except Exception as exc:
            raise RuntimeError(f"Không nạp được ONNX model {path}: {exc}") from exc

        self._ort = ort
        self._session = session
        self._meta = meta
        self._input_name = input_name
        self._output_name = output_name
        self._input_dtype = _ORT_DTYPES[input_node.type]

    def _require_loaded(self) -> tuple[Any, ModelMeta, str, str, np.dtype[Any]]:
        if (
            self._session is None
            or self._meta is None
            or self._input_name is None
            or self._output_name is None
            or self._input_dtype is None
        ):
            raise RuntimeError("OnnxRuntimeBackend chưa load model")
        return self._session, self._meta, self._input_name, self._output_name, self._input_dtype

    def warmup(self, n: int) -> None:
        if n < 0:
            raise ValueError("Số khung warmup không được âm")
        session, meta, input_name, output_name, dtype = self._require_loaded()
        shape = tuple(meta.input["shape"])
        # Warm-up uses a single image/ROI; M2/M3 batch is dynamic by contract.
        resolved = tuple(1 if not isinstance(dim, (int, np.integer)) else int(dim) for dim in shape)
        dummy = np.zeros(resolved, dtype=dtype)
        for _ in range(n):
            session.run([output_name], {input_name: dummy})

    def run(self, batch: np.ndarray) -> np.ndarray:
        session, meta, input_name, output_name, dtype = self._require_loaded()
        value = np.asarray(batch)
        if value.ndim != 4:
            raise ValueError(f"{meta.module}: batch phải là NCHW rank 4, nhận {value.shape}")
        declared = tuple(meta.input["shape"])
        for axis, (expected, found) in enumerate(zip(declared, value.shape)):
            if isinstance(expected, (int, np.integer)) and axis != 0 and int(expected) != int(found):
                raise ValueError(
                    f"{meta.module}: batch shape[{axis}]={found} lệch ModelMeta={expected}"
                )
        output = session.run([output_name], {input_name: np.ascontiguousarray(value, dtype=dtype)})[0]
        result = np.asarray(output)
        if result.ndim != len(meta.output["shape"]):
            raise ContractMismatchError(
                f"{meta.module}: output runtime rank={result.ndim}, ModelMeta={meta.output['shape']}"
            )
        for axis, (expected, found) in enumerate(zip(meta.output["shape"], result.shape)):
            if isinstance(expected, (int, np.integer)) and axis != 0 and int(expected) != int(found):
                raise ContractMismatchError(
                    f"{meta.module}: output shape[{axis}]={found} lệch ModelMeta={expected}"
                )
        return result

    def close(self) -> None:
        # ORT owns device/provider resources through InferenceSession lifetime.
        self._session = None
        self._meta = None
        self._input_name = None
        self._output_name = None
        self._input_dtype = None
        self._ort = None
