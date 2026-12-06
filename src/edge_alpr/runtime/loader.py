"""Validated startup and ownership for the three deployed ALPR modules."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
import logging
import platform
import re
from pathlib import Path
from typing import Any, Callable

from edge_alpr.config import AlprConfig
from edge_alpr.contracts import (
    ModelMeta,
    load_model_meta,
    validate_model_contract,
    verify_manifest_sha256,
)
from edge_alpr.exceptions import ContractMismatchError
from edge_alpr.inference.backend import create_backend
from edge_alpr.plate.voting import PlateVoteAggregator
from edge_alpr.runtime.plate_processor import PlateProcessor
from edge_alpr.runtime.plate_worker import PlateWorker
from edge_alpr.tracking.priority import PrioritySelector
from edge_alpr.tracking.stabilizer import ClassStabilizer
from edge_alpr.tracking.tracker import VehicleTracker
from edge_alpr.detect.plate import PlateDetector
from edge_alpr.detect.vehicle import VehicleDetector

logger = logging.getLogger(__name__)

_MODULE_FILES: dict[str, str] = {
    "m1_vehicle": "vehicle_yolo11n.onnx",
    "m2_plate": "plate_yolo11n.onnx",
    "m3_ocr": "plate_rec_ppocrv5.onnx",
}
_ENGINE_SUFFIX = {"trt": "engine", "rknn": "engine"}


def _symbolic_shape(value: Any) -> tuple[int | str, ...]:
    result: list[int | str] = []
    for dim in value:
        if dim is None or (isinstance(dim, int) and dim == 0):
            result.append("dynamic")
        elif isinstance(dim, int) and dim > 0:
            result.append(dim)
        else:
            result.append(str(dim))
    return tuple(result)


def _inspect_onnx(path: Path, meta: ModelMeta) -> tuple[tuple[int | str, ...], tuple[int | str, ...]]:
    """Read actual ONNX input/output dimensions using the runtime dependency."""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ContractMismatchError("Kiểm tra ONNX cần onnxruntime trong môi trường chạy") from exc
    try:
        providers = list(ort.get_available_providers())
        chosen = ["CPUExecutionProvider"] if "CPUExecutionProvider" in providers else providers[:1]
        session = ort.InferenceSession(str(path), providers=chosen or None)
        inputs, outputs = session.get_inputs(), session.get_outputs()
        input_node = next((node for node in inputs if node.name == meta.input["name"]), None)
        output_node = next((node for node in outputs if node.name == meta.output["name"]), None)
        if input_node is None or output_node is None:
            raise ContractMismatchError(
                f"{meta.module}: không tìm thấy tensor {meta.input['name']!r}/"
                f"{meta.output['name']!r} trong ONNX {path}"
            )
        return _symbolic_shape(input_node.shape), _symbolic_shape(output_node.shape)
    except ContractMismatchError:
        raise
    except Exception as exc:
        raise ContractMismatchError(f"Không thể kiểm tra tensor ONNX {path}: {exc}") from exc


def _device_slug(value: str | None) -> str:
    raw = value or platform.node() or "default"
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("._-")
    if not slug:
        raise ContractMismatchError(f"device_id không hợp lệ: {raw!r}")
    return slug


def _backend_name(configured: str) -> str:
    name = configured.lower()
    if name != "auto":
        return name
    machine = platform.machine().lower()
    from importlib.util import find_spec

    if "aarch64" in machine and find_spec("tensorrt") is not None:
        return "trt"
    if "aarch64" in machine and find_spec("rknnlite") is not None:
        return "rknn"
    return "onnx"


def _validate_engine(engine_path: Path, module: str, device_id: str, precision: str, onnx_hash: str) -> None:
    sidecar = engine_path.with_suffix(".engine.json")
    if not sidecar.is_file() or not engine_path.is_file():
        raise ContractMismatchError(f"Thiếu engine hoặc sidecar engine cho {module}: {engine_path}")
    try:
        record = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractMismatchError(f"Không đọc được sidecar engine {sidecar}: {exc}") from exc
    expected = {
        "schema_version": 1,
        "module": module,
        "device_id": device_id,
        "precision": precision,
        "onnx_sha256": onnx_hash,
    }
    for key, value in expected.items():
        if record.get(key) != value:
            raise ContractMismatchError(
                f"Engine cũ/không hợp lệ {engine_path}: {key}={record.get(key)!r}, cần {value!r}; "
                "hãy chạy scripts/build_engine.py để dựng lại"
            )
    actual_engine_hash = hashlib.sha256(engine_path.read_bytes()).hexdigest()
    if record.get("engine_sha256") != actual_engine_hash:
        raise ContractMismatchError(f"Checksum engine không khớp sidecar: {engine_path}")
    distribution = "tensorrt" if record.get("backend") == "trt" else "rknn-toolkit-lite2"
    expected_runtime = record.get("runtime_version")
    try:
        current_runtime = importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        current_runtime = None
    if current_runtime and expected_runtime and current_runtime != expected_runtime:
        raise ContractMismatchError(
            f"Engine {module} được dựng với {distribution} {expected_runtime}, "
            f"runtime hiện tại là {current_runtime}; hãy dựng lại engine"
        )


@dataclass(slots=True)
class RuntimeComponents:
    """Runtime module instances and their explicit resource ownership."""

    backend_name: str
    device_id: str | None
    m1_detector: VehicleDetector
    m1_backend: Any
    m2_detector: PlateDetector
    plate_processor: PlateProcessor
    tracker: VehicleTracker | None
    plate_worker: PlateWorker | None
    _backends: list[Any]

    def close(self) -> None:
        if self.plate_worker is not None:
            self.plate_worker.close()
        # M2 is owned by PlateProcessor; M1 and M3 are independently owned.
        closed: set[int] = set()
        for backend in self._backends:
            if id(backend) not in closed:
                backend.close()
                closed.add(id(backend))


def load_runtime_components(
    config: AlprConfig,
    models_dir: Path | str,
    *,
    device_id: str | None = None,
    on_track_removed: Callable[[int], None] | None = None,
    single_image: bool = False,
    kalman_conf_scale_squared: bool = False,
) -> RuntimeComponents:
    """Verify artifacts, create one backend per model, and wire the runtime."""
    root = Path(models_dir)
    if not root.is_dir():
        raise ContractMismatchError(f"Thư mục mô hình không tồn tại: {root}")
    config_root = Path(config.config_dir)
    schema_path = config_root / "schemas" / "model_meta.schema.json"
    manifest = root / "MANIFEST.sha256"
    configured_backend = str(config.inference["runtime"]["backend"])
    backend_name = _backend_name(configured_backend)
    precision = str(config.inference["runtime"]["precision"])
    engine_device = _device_slug(device_id) if backend_name in _ENGINE_SUFFIX else None

    backends: list[Any] = []
    metas: dict[str, ModelMeta] = {}
    try:
        for module, filename in _MODULE_FILES.items():
            contract = config.model_contracts["modules"][module]
            configured_path = Path(str(contract.get("onnx", filename)))
            if not configured_path.is_absolute() and configured_path.parts[:1] == ("weights",):
                configured_path = Path(*configured_path.parts[1:])
            onnx_path = (configured_path if configured_path.is_absolute() else root / configured_path).resolve()
            try:
                onnx_path.relative_to(root.resolve())
            except ValueError as exc:
                raise ContractMismatchError(
                    f"Đường dẫn mô hình {module} phải nằm trong models_dir: {onnx_path}"
                ) from exc
            meta_path = onnx_path.with_suffix(".meta.json")
            meta = load_model_meta(meta_path, schema_path)
            if meta.module != module:
                raise ContractMismatchError(f"Sidecar {meta_path} có module={meta.module!r}, cần {module!r}")
            onnx_hash = verify_manifest_sha256(manifest, onnx_path)
            if meta.onnx_sha256.lower() != onnx_hash.lower():
                raise ContractMismatchError(f"{module}: onnx_sha256 trong sidecar không khớp {onnx_path}")
            actual_input, actual_output = _inspect_onnx(onnx_path, meta)
            validate_model_contract(meta, contract, actual_input, actual_output)

            artifact = onnx_path
            if backend_name in _ENGINE_SUFFIX:
                assert engine_device is not None
                artifact = root / "engines" / engine_device / f"{module}.{precision}.engine"
                _validate_engine(artifact, module, engine_device, precision, onnx_hash)
            backend = create_backend(backend_name)
            backend.load(str(artifact), meta)
            backends.append(backend)
            metas[module] = meta

        cfg = config.inference
        m1_backend = backends[0]
        m2_backend = backends[1]
        m3_backend = backends[2]
        m1_detector = VehicleDetector(m1_backend, metas["m1_vehicle"], cfg)
        m2_detector = PlateDetector(m2_backend, metas["m2_plate"], cfg)
        processor = PlateProcessor(
            m2_detector, m3_backend, metas["m3_ocr"], cfg, config.plate_rules
        )
        tracker = None
        worker = None
        if not single_image:
            stabilizer_cfg = cfg.get("stabilizer", cfg.get("class_stabilizer", {}))
            stabilizer = ClassStabilizer(stabilizer_cfg)
            tracker = VehicleTracker(
                cfg["tracker"], on_track_removed=on_track_removed,
                class_stabilizer=stabilizer,
                cfg_runtime=cfg.get("runtime", {}),
                cfg_stabilizer=stabilizer_cfg,
                kalman_conf_scale_squared=kalman_conf_scale_squared,
            )
            worker = PlateWorker(
                int(cfg["runtime"]["plate_queue_depth"]), cfg, processor=processor
            )
        return RuntimeComponents(
            backend_name=backend_name,
            device_id=engine_device,
            m1_detector=m1_detector,
            m1_backend=m1_backend,
            m2_detector=m2_detector,
            plate_processor=processor,
            tracker=tracker,
            plate_worker=worker,
            _backends=backends,
        )
    except Exception:
        for backend in backends:
            try:
                backend.close()
            except Exception:
                logger.exception("Lỗi giải phóng backend trong startup thất bại")
        raise


__all__ = ["RuntimeComponents", "load_runtime_components"]
