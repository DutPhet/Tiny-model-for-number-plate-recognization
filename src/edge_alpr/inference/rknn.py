"""RKNN Lite backend; Rockchip SDK is imported only when loading (§5.2, §8.2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from edge_alpr.contracts import ContractMismatchError, ModelMeta


_DTYPES: dict[str, np.dtype[Any]] = {
    "float16": np.dtype(np.float16),
    "float32": np.dtype(np.float32),
    "uint8": np.dtype(np.uint8),
    "int8": np.dtype(np.int8),
}


def _check_shape(expected: Any, actual: tuple[int, ...], name: str) -> None:
    if len(expected) != len(actual):
        raise ContractMismatchError(f"RKNN {name} rank={len(actual)} lệch ModelMeta={expected}")
    for axis, (want, got) in enumerate(zip(expected, actual)):
        if isinstance(want, (int, np.integer)) and axis != 0 and int(want) != got:
            raise ContractMismatchError(f"RKNN {name} shape[{axis}]={got} lệch ModelMeta={want}")


class RKNNBackend:
    """Backend RKNN-Toolkit-Lite2 với lazy import an toàn trên máy phát triển."""

    def __init__(self) -> None:
        self._rknn: Any = None
        self._meta: ModelMeta | None = None
        self._input_dtype: np.dtype[Any] | None = None
        self._input_name: str | None = None
        self._output_name: str | None = None
        self._core_mask: Any = None

    def load(self, artifact_path: str, meta: ModelMeta) -> None:
        self.close()
        path = Path(artifact_path)
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy RKNN artifact: {path}")
        try:
            from rknnlite.api import RKNNLite
        except ImportError as exc:
            raise RuntimeError(
                "RKNN backend chỉ chạy trên thiết bị đã cài rknn-toolkit-lite2 (RK3588)"
            ) from exc
        dtype_name = str(meta.input.get("dtype", ""))
        if dtype_name not in _DTYPES:
            raise ContractMismatchError(f"{meta.module}: input.dtype không hỗ trợ: {dtype_name!r}")

        rknn = RKNNLite(verbose=False)
        try:
            status = rknn.load_rknn(str(path))
            if status != 0:
                raise RuntimeError(f"RKNNLite.load_rknn trả mã lỗi {status}")
            core_mask = getattr(RKNNLite, "NPU_CORE_AUTO", None)
            kwargs = {} if core_mask is None else {"core_mask": core_mask}
            status = rknn.init_runtime(**kwargs)
            if status != 0:
                raise RuntimeError(f"RKNNLite.init_runtime trả mã lỗi {status}")
        except Exception as exc:
            try:
                rknn.release()
            except Exception:
                pass
            if isinstance(exc, ContractMismatchError):
                raise
            raise RuntimeError(f"Không nạp được RKNN model {path}: {exc}") from exc

        self._rknn = rknn
        self._meta = meta
        self._input_dtype = _DTYPES[dtype_name]
        self._input_name = str(meta.input["name"])
        self._output_name = str(meta.output["name"])
        self._core_mask = core_mask

    def _require_loaded(self) -> tuple[Any, ModelMeta]:
        if self._rknn is None or self._meta is None or self._input_dtype is None:
            raise RuntimeError("RKNNBackend chưa load model")
        return self._rknn, self._meta

    def warmup(self, n: int) -> None:
        if n < 0:
            raise ValueError("Số khung warmup không được âm")
        _, meta = self._require_loaded()
        shape = tuple(1 if not isinstance(v, (int, np.integer)) else int(v) for v in meta.input["shape"])
        dummy = np.zeros(shape, dtype=self._input_dtype)
        for _ in range(n):
            self.run(dummy)

    def run(self, batch: np.ndarray) -> np.ndarray:
        rknn, meta = self._require_loaded()
        value = np.asarray(batch)
        if value.ndim != 4:
            raise ValueError(f"{meta.module}: batch phải là NCHW rank 4, nhận {value.shape}")
        _check_shape(meta.input["shape"], tuple(value.shape), "input")
        value = np.ascontiguousarray(value, dtype=self._input_dtype)
        try:
            outputs = rknn.inference(inputs=[value], data_format=["nchw"])
        except TypeError:
            # Older Lite2 versions lack the data_format keyword. Their RKNN
            # graph input layout is fixed by the compiled model.
            outputs = rknn.inference(inputs=[value])
        if not outputs:
            raise RuntimeError("RKNN inference không trả output tensor")
        output = np.asarray(outputs[0])
        if output.ndim != len(meta.output["shape"]):
            raise ContractMismatchError(
                f"{meta.module}: RKNN output shape={output.shape} lệch sidecar={meta.output['shape']}"
            )
        _check_shape(meta.output["shape"], tuple(output.shape), "output")
        return output

    def close(self) -> None:
        if self._rknn is not None:
            try:
                self._rknn.release()
            finally:
                self._rknn = None
        self._meta = None
        self._input_dtype = None
        self._input_name = self._output_name = None
        self._core_mask = None
