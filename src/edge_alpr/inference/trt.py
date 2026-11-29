"""TensorRT backend with an instance-owned CUDA stream (§1.5, §5.2, §8.2)."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np

from edge_alpr.contracts import ContractMismatchError, ModelMeta


def _cuda_result(result: Any, operation: str) -> Any:
    if isinstance(result, tuple):
        status, *values = result
        if int(status) != 0:
            raise RuntimeError(f"CUDA {operation} thất bại, mã lỗi {status}")
        if len(values) == 0:
            return None
        return values[0] if len(values) == 1 else tuple(values)
    return result


def _shape_matches(expected: Any, actual: Any, what: str) -> None:
    if len(expected) != len(actual):
        raise ContractMismatchError(f"TensorRT {what} rank={len(actual)} lệch ModelMeta={expected}")
    for axis, (want, got) in enumerate(zip(expected, actual)):
        if isinstance(want, (int, np.integer)) and int(want) > 0 and int(got) >= 0 and int(want) != int(got):
            raise ContractMismatchError(
                f"TensorRT {what} shape[{axis}]={got} lệch ModelMeta={want}"
            )


class TensorRTBackend:
    """TensorRT backend; TensorRT/CUDA chỉ được import khi gọi `load()`."""

    def __init__(self) -> None:
        self._trt: Any = None
        self._cuda: Any = None
        self._runtime: Any = None
        self._engine: Any = None
        self._context: Any = None
        self._stream: Any = None
        self._stream_handle: int | None = None
        self._meta: ModelMeta | None = None
        self._input_name: str | None = None
        self._output_name: str | None = None
        self._input_dtype: np.dtype[Any] | None = None
        self._output_dtype: np.dtype[Any] | None = None
        self._device_buffers: dict[str, tuple[int, int]] = {}
        self._lock = threading.Lock()

    @property
    def stream_handle(self) -> int | None:
        """Handle riêng của CUDA stream thuộc instance này (chẩn đoán/test)."""
        return self._stream_handle

    def load(self, artifact_path: str, meta: ModelMeta) -> None:
        self.close()
        path = Path(artifact_path)
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy TensorRT engine: {path}")
        try:
            import tensorrt as trt
        except ImportError as exc:
            raise RuntimeError(
                "TensorRT backend chỉ chạy trên thiết bị đã cài TensorRT Python bindings"
            ) from exc
        try:
            try:
                from cuda.bindings import runtime as cudart
            except ImportError:
                # Compatibility with earlier cuda-python package layouts.
                from cuda import cudart
        except ImportError as exc:
            raise RuntimeError(
                "TensorRT backend cần CUDA Python bindings (`cuda-python`) để tạo stream/buffer"
            ) from exc

        try:
            logger = trt.Logger(trt.Logger.WARNING)
            runtime = trt.Runtime(logger)
            engine = runtime.deserialize_cuda_engine(path.read_bytes())
            if engine is None:
                raise RuntimeError(f"TensorRT không deserialize được engine {path}")
            context = engine.create_execution_context()
            if context is None:
                raise RuntimeError("TensorRT không tạo được execution context")

            input_name = str(meta.input["name"])
            output_name = str(meta.output["name"])
            io_names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
            if input_name not in io_names:
                raise ContractMismatchError(f"TensorRT thiếu input {input_name!r}; có {io_names}")
            if output_name not in io_names:
                raise ContractMismatchError(f"TensorRT thiếu output {output_name!r}; có {io_names}")
            if engine.get_tensor_mode(input_name) != trt.TensorIOMode.INPUT:
                raise ContractMismatchError(f"TensorRT tensor {input_name!r} không phải input")
            if engine.get_tensor_mode(output_name) != trt.TensorIOMode.OUTPUT:
                raise ContractMismatchError(f"TensorRT tensor {output_name!r} không phải output")

            in_dtype = np.dtype(trt.nptype(engine.get_tensor_dtype(input_name)))
            out_dtype = np.dtype(trt.nptype(engine.get_tensor_dtype(output_name)))
            declared_dtype = np.dtype(str(meta.input["dtype"]))
            if in_dtype != declared_dtype:
                raise ContractMismatchError(
                    f"TensorRT input dtype={in_dtype} lệch ModelMeta={declared_dtype}"
                )

            # Resolve dynamic batch to one for metadata shape comparison and
            # reserve a usable profile shape before creating reusable buffers.
            declared_input = tuple(int(v) if isinstance(v, (int, np.integer)) else -1 for v in meta.input["shape"])
            input_shape = tuple(engine.get_tensor_shape(input_name))
            if any(int(dim) < 0 for dim in input_shape):
                warm_shape = tuple(
                    int(declared_input[i]) if int(declared_input[i]) > 0 else 1
                    for i in range(len(input_shape))
                )
                if not context.set_input_shape(input_name, warm_shape):
                    raise ContractMismatchError(f"TensorRT không chấp nhận input shape {warm_shape}")
                input_shape = tuple(context.get_tensor_shape(input_name))
            _shape_matches(declared_input, input_shape, "input")
            if all(isinstance(v, (int, np.integer)) for v in meta.output["shape"]):
                out_shape = tuple(context.get_tensor_shape(output_name))
                if all(int(v) >= 0 for v in out_shape):
                    _shape_matches(meta.output["shape"], out_shape, "output")

            stream = _cuda_result(cudart.cudaStreamCreate(), "cudaStreamCreate")
            self._trt, self._cuda = trt, cudart
            self._runtime, self._engine, self._context = runtime, engine, context
            self._stream = stream
            self._stream_handle = int(stream)
            self._meta = meta
            self._input_name, self._output_name = input_name, output_name
            self._input_dtype, self._output_dtype = in_dtype, out_dtype
        except ContractMismatchError:
            self.close()
            raise
        except Exception as exc:
            self.close()
            raise RuntimeError(f"Không nạp được TensorRT engine {path}: {exc}") from exc

    def _require_loaded(self) -> tuple[Any, Any, Any, ModelMeta, str, str]:
        if any(v is None for v in (self._cuda, self._context, self._engine, self._meta,
                                   self._input_name, self._output_name, self._stream_handle)):
            raise RuntimeError("TensorRTBackend chưa load engine")
        return self._cuda, self._context, self._engine, self._meta, self._input_name, self._output_name

    def _set_buffer(self, name: str, nbytes: int) -> int:
        cuda, context, _, _, _, _ = self._require_loaded()
        current = self._device_buffers.get(name)
        if current is None or current[1] < nbytes:
            if current is not None:
                _cuda_result(cuda.cudaFree(current[0]), "cudaFree")
            ptr = _cuda_result(cuda.cudaMalloc(nbytes), "cudaMalloc")
            ptr = int(ptr)
            self._device_buffers[name] = (ptr, nbytes)
        ptr = self._device_buffers[name][0]
        if not context.set_tensor_address(name, ptr):
            raise RuntimeError(f"TensorRT không gắn được device buffer cho {name!r}")
        return ptr

    def _infer(self, batch: np.ndarray) -> np.ndarray:
        cuda, context, _, meta, input_name, output_name = self._require_loaded()
        if self._input_dtype is None or self._output_dtype is None or self._stream_handle is None:
            raise RuntimeError("TensorRT dtype/stream chưa được khởi tạo")
        inputs = np.ascontiguousarray(batch, dtype=self._input_dtype)
        if not context.set_input_shape(input_name, tuple(inputs.shape)):
            raise ValueError(f"TensorRT không chấp nhận batch shape {inputs.shape}")
        out_shape = tuple(int(v) for v in context.get_tensor_shape(output_name))
        if not out_shape or any(v <= 0 for v in out_shape):
            raise ContractMismatchError(f"TensorRT output shape không hợp lệ: {out_shape}")
        out = np.empty(out_shape, dtype=self._output_dtype)
        in_ptr = self._set_buffer(input_name, inputs.nbytes)
        out_ptr = self._set_buffer(output_name, out.nbytes)
        _cuda_result(
            cuda.cudaMemcpyAsync(
                in_ptr, int(inputs.ctypes.data), inputs.nbytes,
                cuda.cudaMemcpyKind.cudaMemcpyHostToDevice, self._stream
            ),
            "cudaMemcpyAsync(H2D)",
        )
        if not context.execute_async_v3(self._stream_handle):
            raise RuntimeError("TensorRT execute_async_v3 trả về thất bại")
        _cuda_result(
            cuda.cudaMemcpyAsync(
                int(out.ctypes.data), out_ptr, out.nbytes,
                cuda.cudaMemcpyKind.cudaMemcpyDeviceToHost, self._stream
            ),
            "cudaMemcpyAsync(D2H)",
        )
        _cuda_result(cuda.cudaStreamSynchronize(self._stream), "cudaStreamSynchronize")
        if len(out_shape) != len(meta.output["shape"]):
            raise ContractMismatchError(
                f"{meta.module}: TensorRT output shape {out_shape} lệch sidecar {meta.output['shape']}"
            )
        for axis, (expected, actual) in enumerate(zip(meta.output["shape"], out_shape)):
            if axis != 0 and isinstance(expected, (int, np.integer)) and int(expected) != actual:
                raise ContractMismatchError(
                    f"{meta.module}: TensorRT output shape[{axis}]={actual} lệch sidecar={expected}"
                )
        return out

    def warmup(self, n: int) -> None:
        if n < 0:
            raise ValueError("Số khung warmup không được âm")
        _, _, _, meta, _, _ = self._require_loaded()
        shape = tuple(1 if not isinstance(v, (int, np.integer)) else int(v) for v in meta.input["shape"])
        dummy = np.zeros(shape, dtype=self._input_dtype)
        for _ in range(n):
            self.run(dummy)

    def run(self, batch: np.ndarray) -> np.ndarray:
        self._require_loaded()
        with self._lock:
            return self._infer(batch)

    def close(self) -> None:
        cuda = self._cuda
        if cuda is not None:
            for ptr, _ in self._device_buffers.values():
                try:
                    _cuda_result(cuda.cudaFree(ptr), "cudaFree")
                except Exception:
                    pass
            if self._stream is not None:
                try:
                    _cuda_result(cuda.cudaStreamDestroy(self._stream), "cudaStreamDestroy")
                except Exception:
                    pass
        self._device_buffers.clear()
        self._stream = self._stream_handle = None
        self._context = self._engine = self._runtime = None
        self._meta = None
        self._input_name = self._output_name = None
        self._input_dtype = self._output_dtype = None
        self._trt = self._cuda = None
