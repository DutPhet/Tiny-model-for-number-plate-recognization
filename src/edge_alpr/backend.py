"""Lightweight ONNX Runtime backend and shared image-coordinate transforms."""

from __future__ import annotations

import json
import logging
import os
import re
import sysconfig
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any, Sequence

import cv2
import numpy as np

from edge_alpr.exceptions import ContractMismatchError
from edge_alpr.types import LetterboxInfo


_DLL_HANDLES: dict[Path, Any] = {}
_DLL_LOCK = Lock()
_CUDA_PRELOADED = False


def register_nvidia_bin_directories() -> None:
    """Keep Windows DLL search handles alive for the lifetime of ORT sessions."""
    if os.name != "nt":
        return
    with _DLL_LOCK:
        directories: set[Path] = set()
        for site in {sysconfig.get_path("purelib"), sysconfig.get_path("platlib")}:
            site_path = Path(site)
            directories.update((site_path / "nvidia").glob("*/bin"))
            # PyTorch wheels on Windows bundle CUDA/cuDNN DLLs under torch/lib.
            # Register that directory when present without importing torch, so
            # the ONNX runtime path can use those DLLs but has no torch dependency.
            torch_lib = site_path / "torch" / "lib"
            if torch_lib.is_dir():
                directories.add(torch_lib)
        for directory in sorted(directories):
            if directory.is_dir() and directory not in _DLL_HANDLES:
                _DLL_HANDLES[directory] = os.add_dll_directory(str(directory))
                logging.getLogger(__name__).info("Registered CUDA DLL directory %s", directory)


def register_cuda_dll_directories() -> None:
    global _CUDA_PRELOADED
    register_nvidia_bin_directories()
    if os.name != "nt":
        return
    with _DLL_LOCK:
        if _CUDA_PRELOADED:
            return
        # Some ORT builds resolve provider dependencies with LoadLibrary rather
        # than the Python DLL search flags. Load the installed CUDA 12 DLLs first.
        import onnxruntime as ort

        preload = getattr(ort, "preload_dlls", None)
        if callable(preload):
            preload(directory="" if _DLL_HANDLES else None)
            _CUDA_PRELOADED = True


_MODULE_ALIASES: dict[str, str] = {
    "m1": "m1_vehicle",
    "m1_vehicle": "m1_vehicle",
    "m2": "m2_plate",
    "m2_plate": "m2_plate",
    "m3": "m3_ocr",
    "m3_ocr": "m3_ocr",
}

_DEFAULT_ARCHES: dict[str, str] = {
    "m1_vehicle": "yolo",
    "m2_plate": "yolo",
    "m3_ocr": "ppocr",
}
_MODULE_ARCHES: dict[str, frozenset[str]] = {
    "m1_vehicle": frozenset({"yolo", "dfine"}),
    "m2_plate": frozenset({"yolo"}),
    "m3_ocr": frozenset({"ppocr", "lprnet"}),
}


def _meta_defaults(module: str, arch: str) -> tuple[dict[str, Any], dict[str, Any]]:
    if arch == "ppocr":
        preprocess = {
            "resize_mode": "pad_right", "pad_value": 114, "color_order": "RGB",
            "mean": 0.5, "std": 0.5, "scale": 1.0 / 255.0,
        }
    elif arch == "lprnet":
        preprocess = {
            "resize_mode": "stretch", "pad_value": 114, "color_order": "BGR",
            "mean": 0.5, "std": 0.5, "scale": 1.0 / 255.0,
        }
    else:
        preprocess = {
            "resize_mode": "letterbox", "pad_value": 114, "color_order": "RGB",
            "mean": 0.0, "std": 1.0, "scale": 1.0 / 255.0,
        }
    min_timesteps = 18 if arch == "lprnet" else 21 if arch == "ppocr" else 1
    postprocess = {
        "use_nms": arch == "yolo",
        "blank_idx": 0,
        "min_timesteps": min_timesteps,
    }
    return preprocess, postprocess


def _validate_normalization_value(value: Any, name: str) -> None:
    if isinstance(value, bool):
        raise ContractMismatchError(f"preprocess.{name} phải là số hoặc ba số")
    if isinstance(value, (int, float)):
        values = [float(value)]
    elif isinstance(value, (list, tuple)) and len(value) == 3:
        if any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in value):
            raise ContractMismatchError(f"preprocess.{name} phải là số hoặc ba số")
        values = [float(item) for item in value]
    else:
        raise ContractMismatchError(f"preprocess.{name} phải là số hoặc ba số")
    if any(not np.isfinite(item) for item in values):
        raise ContractMismatchError(f"preprocess.{name} phải hữu hạn")
    if name == "std" and any(item == 0.0 for item in values):
        raise ContractMismatchError("preprocess.std không được bằng 0")


@dataclass(frozen=True, slots=True)
class ModelMeta:
    """Stable subset of a model sidecar used by the runtime contract."""

    module: str
    input_hw: tuple[int, int]
    class_names: tuple[str, ...] | None
    charset: str | None
    output_layout: str
    input_name: str | None = None
    output_name: str | None = None
    input_shape: tuple[Any, ...] | None = None
    output_shape: tuple[Any, ...] | None = None
    arch: str = "yolo"
    preprocess: dict[str, Any] | None = None
    postprocess: dict[str, Any] | None = None
    outputs: list[dict[str, Any]] | None = None

    @classmethod
    def from_path(cls, path: Path) -> "ModelMeta":
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ContractMismatchError(f"Không đọc được sidecar model {path}: {exc}") from exc
        if not isinstance(raw, dict):
            raise ContractMismatchError(f"Sidecar model phải là JSON object: {path}")

        input_meta = raw.get("input", {})
        output_meta = raw.get("output", {})
        if not isinstance(input_meta, dict) or not isinstance(output_meta, dict):
            raise ContractMismatchError("ModelMeta.input và ModelMeta.output phải là object")
        module = raw.get("module")
        if not isinstance(module, str) or not module:
            raise ContractMismatchError("Sidecar thiếu module hợp lệ")
        canonical_module = _MODULE_ALIASES.get(module, module)
        default_arch = _DEFAULT_ARCHES.get(canonical_module, "yolo")
        arch = raw.get("arch", default_arch)
        if not isinstance(arch, str) or arch not in {"yolo", "ppocr", "dfine", "lprnet"}:
            raise ContractMismatchError(f"Sidecar arch không được hỗ trợ: {arch!r}")
        allowed_arches = _MODULE_ARCHES.get(canonical_module)
        if allowed_arches is not None and arch not in allowed_arches:
            raise ContractMismatchError(
                f"arch={arch!r} không hợp lệ cho module={canonical_module!r}"
            )
        shape = input_meta.get("shape")
        input_hw = raw.get("input_hw")
        if input_hw is None and isinstance(shape, (list, tuple)) and len(shape) == 4:
            input_hw = shape[2:4]
        if not isinstance(input_hw, (list, tuple)) or len(input_hw) != 2:
            raise ContractMismatchError("Sidecar cần input_hw=[H, W] hoặc input.shape=[N,C,H,W]")
        if any(isinstance(value, bool) for value in input_hw):
            raise ContractMismatchError(f"input_hw không được chứa bool: {input_hw!r}")
        try:
            hw = (int(input_hw[0]), int(input_hw[1]))
        except (TypeError, ValueError) as exc:
            raise ContractMismatchError(f"input_hw không hợp lệ: {input_hw!r}") from exc
        if min(hw) <= 0:
            raise ContractMismatchError(f"input_hw phải dương: {hw}")

        names = raw.get("class_names")
        if names is not None and (
            not isinstance(names, list)
            or not names
            or not all(isinstance(x, str) for x in names)
        ):
            raise ContractMismatchError("class_names phải là danh sách chuỗi")
        charset = raw.get("charset")
        if charset is not None and (not isinstance(charset, str) or not charset):
            raise ContractMismatchError("charset phải là chuỗi")
        if names is None and charset is None:
            raise ContractMismatchError("Sidecar cần class_names hoặc charset")
        output_layout = raw.get("output_layout", output_meta.get("layout"))
        raw_outputs = raw.get("outputs")
        if raw_outputs is not None and (
            not isinstance(raw_outputs, list)
            or not raw_outputs
            or not all(isinstance(item, dict) for item in raw_outputs)
        ):
            raise ContractMismatchError("outputs phải là danh sách object không rỗng")
        if raw_outputs is not None:
            for index, spec in enumerate(raw_outputs):
                if "name" in spec and (
                    not isinstance(spec["name"], str) or not spec["name"]
                ):
                    raise ContractMismatchError(f"outputs[{index}].name phải là chuỗi không rỗng")
                if "shape" in spec and not isinstance(spec["shape"], (list, tuple)):
                    raise ContractMismatchError(f"outputs[{index}].shape phải là danh sách")
        if not isinstance(output_layout, str) or not output_layout:
            if canonical_module == "m1_vehicle" and arch == "dfine":
                output_layout = "dfine_logits_boxes"
            else:
                raise ContractMismatchError("Sidecar thiếu output_layout/output.layout")

        preprocess, postprocess = _meta_defaults(canonical_module, arch)
        raw_preprocess = raw.get("preprocess", {})
        raw_postprocess = raw.get("postprocess", {})
        if not isinstance(raw_preprocess, dict) or not isinstance(raw_postprocess, dict):
            raise ContractMismatchError("preprocess và postprocess phải là object")
        # Older PaddleOCR sidecars stored the channel order under input rather
        # than preprocess. Preserve the v5 default when the key is absent.
        if "color_order" not in raw_preprocess and "color_order" in input_meta:
            raw_preprocess = {**raw_preprocess, "color_order": input_meta["color_order"]}
        preprocess.update(raw_preprocess)
        postprocess.update(raw_postprocess)
        if preprocess.get("resize_mode") not in {"letterbox", "pad_right", "stretch"}:
            raise ContractMismatchError("preprocess.resize_mode không được hỗ trợ")
        if preprocess.get("color_order") not in {"RGB", "BGR"}:
            raise ContractMismatchError("preprocess.color_order phải là RGB hoặc BGR")
        pad_value = preprocess.get("pad_value")
        if isinstance(pad_value, bool) or not isinstance(pad_value, (int, float)) or not 0 <= pad_value <= 255:
            raise ContractMismatchError("preprocess.pad_value phải thuộc [0, 255]")
        scale = preprocess.get("scale")
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not np.isfinite(scale) or scale <= 0:
            raise ContractMismatchError("preprocess.scale phải là số hữu hạn dương")
        _validate_normalization_value(preprocess.get("mean"), "mean")
        _validate_normalization_value(preprocess.get("std"), "std")
        if not isinstance(postprocess.get("use_nms"), bool):
            raise ContractMismatchError("postprocess.use_nms phải là bool")
        for key in ("blank_idx", "min_timesteps"):
            value = postprocess.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value < (0 if key == "blank_idx" else 1):
                raise ContractMismatchError(f"postprocess.{key} không hợp lệ")

        return cls(
            module=module,
            input_hw=hw,
            class_names=tuple(names) if names is not None else None,
            charset=charset,
            output_layout=output_layout,
            input_name=input_meta.get("name"),
            output_name=output_meta.get("name"),
            input_shape=tuple(shape) if isinstance(shape, (list, tuple)) else None,
            output_shape=(
                tuple(output_meta["shape"])
                if isinstance(output_meta.get("shape"), (list, tuple))
                else None
            ),
            arch=arch,
            preprocess=preprocess,
            postprocess=postprocess,
            outputs=[dict(item) for item in raw_outputs] if raw_outputs is not None else None,
        )


def letterbox_image(
    image_bgr: np.ndarray,
    target_hw: tuple[int, int],
    pad_value: int = 114,
    *,
    out: np.ndarray | None = None,
) -> tuple[np.ndarray, LetterboxInfo]:
    """Resize BGR image into centered RGB float32 NCHW-ready letterbox tensor."""
    image = np.asarray(image_bgr)
    if image.ndim != 3 or image.shape[2] != 3 or image.shape[0] < 1 or image.shape[1] < 1:
        raise ValueError("image_bgr phải có shape (H, W, 3) và kích thước dương")
    target_h, target_w = (int(target_hw[0]), int(target_hw[1]))
    if target_h < 1 or target_w < 1:
        raise ValueError("target_hw phải có kích thước dương")
    if not 0 <= int(pad_value) <= 255:
        raise ValueError("pad_value phải nằm trong [0, 255]")

    orig_h, orig_w = image.shape[:2]
    scale = min(target_w / orig_w, target_h / orig_h)
    resized_w = min(target_w, max(1, int(round(orig_w * scale))))
    resized_h = min(target_h, max(1, int(round(orig_h * scale))))
    resized = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
    pad_x = (target_w - resized_w) // 2
    pad_y = (target_h - resized_h) // 2
    tensor = np.empty((3, target_h, target_w), np.float32) if out is None else out
    if resized_h != target_h or resized_w != target_w:
        tensor.fill(pad_value / 255.0)
    np.divide(resized[:, :, ::-1].transpose(2, 0, 1), np.float32(255),
              out=tensor[:, pad_y:pad_y + resized_h, pad_x:pad_x + resized_w])
    info = LetterboxInfo(
        scale=float(scale),
        pad_x=float(pad_x),
        pad_y=float(pad_y),
        orig_hw=(orig_h, orig_w),
        target_hw=(target_h, target_w),
    )
    return tensor, info


def unletterbox_boxes(
    boxes_xyxy: np.ndarray,
    lb: LetterboxInfo,
    clamp_to_orig: bool = True,
) -> np.ndarray:
    """Map `xyxy` boxes from letterbox tensor pixels back to original pixels."""
    boxes = np.asarray(boxes_xyxy, dtype=np.float32)
    if boxes.shape == (4,):
        result = boxes.copy()
    elif boxes.ndim >= 2 and boxes.shape[-1] == 4:
        result = boxes.copy()
    else:
        raise ValueError(f"boxes_xyxy phải có shape (..., 4), nhận {boxes.shape}")
    if lb.scale <= 0:
        raise ValueError("LetterboxInfo.scale phải dương")
    result[..., (0, 2)] = (result[..., (0, 2)] - lb.pad_x) / lb.scale
    result[..., (1, 3)] = (result[..., (1, 3)] - lb.pad_y) / lb.scale
    if clamp_to_orig:
        orig_h, orig_w = lb.orig_hw
        result[..., (0, 2)] = np.clip(result[..., (0, 2)], 0.0, float(orig_w))
        result[..., (1, 3)] = np.clip(result[..., (1, 3)], 0.0, float(orig_h))
    return result


def to_relative_box(box_xyxy: np.ndarray, ref_box_xyxy: np.ndarray) -> np.ndarray:
    """Express a pixel box relative to another box, without clamping to [0, 1]."""
    box = np.asarray(box_xyxy, dtype=np.float32)
    ref = np.asarray(ref_box_xyxy, dtype=np.float32)
    if box.shape != (4,) or ref.shape != (4,):
        raise ValueError("box_xyxy và ref_box_xyxy phải có shape (4,)")
    width = float(ref[2] - ref[0])
    height = float(ref[3] - ref[1])
    if width <= 0 or height <= 0:
        raise ValueError("ref_box_xyxy phải có chiều rộng và chiều cao dương")
    return np.asarray(
        [
            (box[0] - ref[0]) / width,
            (box[1] - ref[1]) / height,
            (box[2] - ref[0]) / width,
            (box[3] - ref[1]) / height,
        ],
        dtype=np.float32,
    )


def from_relative_box(
    rel_box: np.ndarray,
    ref_box_xyxy: np.ndarray,
    frame_hw: tuple[int, int],
) -> np.ndarray:
    """Project a relative box to current-frame pixels, then clamp to frame bounds."""
    rel = np.asarray(rel_box, dtype=np.float32)
    ref = np.asarray(ref_box_xyxy, dtype=np.float32)
    if rel.shape != (4,) or ref.shape != (4,):
        raise ValueError("rel_box và ref_box_xyxy phải có shape (4,)")
    frame_h, frame_w = int(frame_hw[0]), int(frame_hw[1])
    if frame_h < 1 or frame_w < 1:
        raise ValueError("frame_hw phải có kích thước dương")
    width, height = ref[2] - ref[0], ref[3] - ref[1]
    if width <= 0 or height <= 0:
        raise ValueError("ref_box_xyxy phải có chiều rộng và chiều cao dương")
    projected = np.asarray(
        [
            ref[0] + rel[0] * width,
            ref[1] + rel[1] * height,
            ref[0] + rel[2] * width,
            ref[1] + rel[3] * height,
        ],
        dtype=np.float32,
    )
    projected[[0, 2]] = np.clip(projected[[0, 2]], 0.0, float(frame_w))
    projected[[1, 3]] = np.clip(projected[[1, 3]], 0.0, float(frame_h))
    return projected


def _is_int_dim(value: Any) -> bool:
    """Return whether a tensor dimension is an integer rather than a symbolic axis."""
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _shape_matches(declared: Sequence[Any], actual: Sequence[Any]) -> bool:
    if len(declared) != len(actual):
        return False
    for want, got in zip(declared, actual):
        if not _is_int_dim(got):
            # Symbolic dimensions are resolved by checking actual tensors in run().
            continue
        if _is_int_dim(want):
            if int(want) != int(got):
                return False
            continue
        if isinstance(want, str):
            lower_bound = re.match(r".*>=\s*(\d+)$", want)
            if lower_bound and int(got) < int(lower_bound.group(1)):
                return False
    return True


def _embedded_metadata_values(custom_meta: Mapping[str, Any], key: str) -> list[Any]:
    """Get sidecar metadata aliases supported by the ONNX exporter."""
    aliases = (key, f"edge_alpr_{key}", f"edge_alpr.{key}")
    return [custom_meta[alias] for alias in aliases if alias in custom_meta]


def _parse_embedded_json(value: Any, key: str) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError as exc:
        raise ContractMismatchError(f"ONNX metadata {key} không phải JSON hợp lệ: {value!r}") from exc


def create_ort_session(ort: Any, path: Path, providers: Sequence[str]) -> Any:
    if "CUDAExecutionProvider" not in providers:
        return ort.InferenceSession(str(path), providers=providers)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    selected = [(p, {"cudnn_conv_algo_search": "HEURISTIC"}) if p == "CUDAExecutionProvider" else p
                for p in providers]
    return ort.InferenceSession(str(path), sess_options=options, providers=selected)


class OnnxBackend:
    """ONNX Runtime inference session with sidecar and tensor-shape checks."""

    def __init__(
        self,
        onnx_path: str | Path,
        meta_path: str | Path | None = None,
        *,
        expected_module: str | None = None,
        expected_input_hw: tuple[int, int] | None = None,
        expected_classes: Sequence[str] | None = None,
        expected_charset: str | None = None,
        provider: str = "auto",
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.meta_path = Path(meta_path) if meta_path is not None else self.onnx_path.with_suffix(".meta.json")
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy ONNX model: {self.onnx_path}")
        self.meta = ModelMeta.from_path(self.meta_path)
        self._validate_expected(
            expected_module, expected_input_hw, expected_classes, expected_charset
        )
        if provider != "cpu":
            register_nvidia_bin_directories()
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError("OnnxBackend cần cài onnxruntime") from exc

        available = list(ort.get_available_providers())
        if provider not in {"auto", "cuda", "cpu"}:
            raise ValueError("provider phải là 'auto', 'cuda' hoặc 'cpu'")
        if provider == "cpu":
            providers = ["CPUExecutionProvider"]
        elif provider == "cuda":
            if "CUDAExecutionProvider" not in available:
                raise RuntimeError("CUDAExecutionProvider không khả dụng")
            providers = ["CUDAExecutionProvider"]
            if "CPUExecutionProvider" in available:
                providers.append("CPUExecutionProvider")
        elif "CUDAExecutionProvider" in available:
            providers = ["CUDAExecutionProvider"]
            if "CPUExecutionProvider" in available:
                providers.append("CPUExecutionProvider")
        elif "CPUExecutionProvider" in available:
            providers = ["CPUExecutionProvider"]
        else:
            raise RuntimeError("ONNX Runtime không có CUDA hoặc CPU execution provider")

        if "CUDAExecutionProvider" in providers:
            register_cuda_dll_directories()
        self.session = create_ort_session(ort, self.onnx_path, providers)
        actual = self.providers
        logging.getLogger(__name__).info("ONNX %s | requested=%s | available=%s | active=%s",
                                        self.onnx_path.name, provider, available, actual)
        if provider != "cpu" and actual and actual[0] == "CPUExecutionProvider":
            logging.getLogger(__name__).warning(
                "%s uses CPU. Requested %s, ORT %s, providers available %s; inspect CUDA 12 and cuDNN DLLs.",
                self.onnx_path.name, provider, getattr(ort, "__version__", "?"), available)
        model_meta_getter = getattr(self.session, "get_modelmeta", None)
        model_meta = model_meta_getter() if callable(model_meta_getter) else None
        custom_meta = getattr(model_meta, "custom_metadata_map", None)
        if not isinstance(custom_meta, Mapping):
            custom_meta = {}

        for embedded_module in _embedded_metadata_values(custom_meta, "module"):
            if (
                not isinstance(embedded_module, str)
                or _MODULE_ALIASES.get(embedded_module, embedded_module)
                != _MODULE_ALIASES.get(self.meta.module, self.meta.module)
            ):
                raise ContractMismatchError(
                    f"ONNX embedded module={embedded_module!r} không khớp "
                    f"ModelMeta module={self.meta.module!r}"
                )

        for embedded_arch in _embedded_metadata_values(custom_meta, "arch"):
            if embedded_arch != self.meta.arch:
                raise ContractMismatchError(
                    f"ONNX embedded arch={embedded_arch!r} không khớp "
                    f"ModelMeta arch={self.meta.arch!r}"
                )

        for embedded_input_hw in _embedded_metadata_values(custom_meta, "input_hw"):
            parsed_input_hw = _parse_embedded_json(embedded_input_hw, "input_hw")
            if (
                not isinstance(parsed_input_hw, (list, tuple))
                or len(parsed_input_hw) != 2
                or not all(_is_int_dim(value) for value in parsed_input_hw)
                or tuple(int(value) for value in parsed_input_hw) != self.meta.input_hw
            ):
                raise ContractMismatchError(
                    f"ONNX embedded input_hw={parsed_input_hw!r} không khớp "
                    f"ModelMeta input_hw={self.meta.input_hw}"
                )

        for embedded_class_names in _embedded_metadata_values(custom_meta, "class_names"):
            parsed_class_names = _parse_embedded_json(embedded_class_names, "class_names")
            if (
                not isinstance(parsed_class_names, (list, tuple))
                or not all(isinstance(name, str) for name in parsed_class_names)
                or tuple(parsed_class_names) != self.meta.class_names
            ):
                raise ContractMismatchError(
                    f"ONNX embedded class_names={parsed_class_names!r} không khớp "
                    f"ModelMeta class_names={self.meta.class_names}"
                )

        for embedded_charset in _embedded_metadata_values(custom_meta, "charset"):
            if embedded_charset != self.meta.charset:
                raise ContractMismatchError(
                    f"ONNX embedded charset={embedded_charset!r} không khớp "
                    f"ModelMeta charset={self.meta.charset!r}"
                )

        if self.meta.arch == "dfine":
            for layout in _embedded_metadata_values(custom_meta, "output_layout"):
                if layout != self.meta.output_layout:
                    raise ContractMismatchError("D-FINE output_layout khác sidecar")
            for key in ("preprocess", "postprocess"):
                declared = getattr(self.meta, key) or {}
                for raw in _embedded_metadata_values(custom_meta, key):
                    embedded = _parse_embedded_json(raw, key)
                    if not isinstance(embedded, dict) or any(
                        declared.get(k) != v for k, v in embedded.items()
                    ):
                        raise ContractMismatchError(f"D-FINE {key} khác sidecar")

        inputs = self.session.get_inputs()
        output_nodes = self.session.get_outputs()
        if len(inputs) != 1 or not output_nodes:
            raise ContractMismatchError("ONNX backend yêu cầu đúng một input và ít nhất một output")
        supports_multiple = self.meta.arch == "dfine" or self.meta.outputs is not None
        if len(output_nodes) != 1 and not supports_multiple:
            raise ContractMismatchError("ONNX backend chỉ cho phép nhiều output với D-FINE hoặc sidecar outputs")
        if self.meta.outputs is not None and len(self.meta.outputs) != len(output_nodes):
            raise ContractMismatchError(
                f"Sidecar khai báo {len(self.meta.outputs)} outputs nhưng ONNX graph có {len(output_nodes)}"
            )

        input_node = inputs[0]
        self.input_name = self.meta.input_name or input_node.name
        if self.input_name != input_node.name:
            raise ContractMismatchError("Tên input trong ModelMeta không khớp ONNX graph")
        self.output_names = tuple(node.name for node in output_nodes)
        if self.meta.arch == "dfine":
            if len(output_nodes) != 2 or self.meta.output_layout != "dfine_logits_boxes":
                raise ContractMismatchError("D-FINE cần hai đầu ra logits và boxes")
            for spec in self.meta.outputs or ():
                name = spec.get("name")
                if name in ("logits", "boxes") and spec.get("role", name) != name:
                    raise ContractMismatchError(f"D-FINE role không khớp tên output {name}")
        self.output_name = self.meta.output_name if len(output_nodes) == 1 else None
        if len(output_nodes) == 1 and self.output_name is not None and self.output_name != output_nodes[0].name:
            raise ContractMismatchError("Tên output trong ModelMeta không khớp ONNX graph")
        if self.meta.output_name is not None and len(output_nodes) > 1 and self.meta.output_name not in self.output_names:
            raise ContractMismatchError("output.name trong ModelMeta không thuộc ONNX graph")

        self._output_shapes: dict[str, tuple[Any, ...] | None] = {
            node.name: None for node in output_nodes
        }
        if self.meta.outputs is not None:
            named_specs: dict[str, dict[str, Any]] = {}
            unnamed_specs: list[dict[str, Any]] = []
            for spec in self.meta.outputs:
                name = spec.get("name")
                if name is None:
                    unnamed_specs.append(spec)
                elif not isinstance(name, str) or name not in self.output_names or name in named_specs:
                    raise ContractMismatchError(f"outputs chứa tên không hợp lệ/trùng: {name!r}")
                else:
                    named_specs[name] = spec
            remaining_names = [name for name in self.output_names if name not in named_specs]
            if len(unnamed_specs) != len(remaining_names):
                raise ContractMismatchError("Sidecar outputs không ánh xạ đủ ONNX outputs")
            for name, spec in zip(remaining_names, unnamed_specs):
                named_specs[name] = spec
            for name, spec in named_specs.items():
                shape = spec.get("shape")
                if isinstance(shape, (list, tuple)):
                    self._output_shapes[name] = tuple(shape)
        elif len(output_nodes) == 1 and self.meta.output_shape is not None:
            self._output_shapes[output_nodes[0].name] = self.meta.output_shape
        elif self.meta.output_shape is not None:
            primary_name = self.meta.output_name or self.output_names[0]
            self._output_shapes[primary_name] = self.meta.output_shape

        actual_input_shape = tuple(input_node.shape)
        if len(actual_input_shape) != 4:
            raise ContractMismatchError(f"ONNX input phải là NCHW rank 4, nhận {actual_input_shape}")
        if _is_int_dim(actual_input_shape[1]) and int(actual_input_shape[1]) != 3:
            raise ContractMismatchError(
                f"ONNX input shape {actual_input_shape} lệch input_hw={self.meta.input_hw}"
            )
        for axis, actual_dim, expected_dim in zip(("H", "W"), actual_input_shape[2:], self.meta.input_hw):
            if _is_int_dim(actual_dim) and int(actual_dim) != expected_dim:
                raise ContractMismatchError(
                    f"ONNX input {axis}={actual_dim} lệch input_hw={self.meta.input_hw}"
                )
        if self.meta.input_shape is not None and not _shape_matches(
            self.meta.input_shape, actual_input_shape
        ):
            raise ContractMismatchError(
                f"ONNX input shape {actual_input_shape} lệch ModelMeta {self.meta.input_shape}"
            )
        for output_node in output_nodes:
            declared_shape = self._output_shapes[output_node.name]
            if declared_shape is not None and not _shape_matches(declared_shape, tuple(output_node.shape)):
                raise ContractMismatchError(
                    f"ONNX output {output_node.name} shape {tuple(output_node.shape)} "
                    f"lệch ModelMeta {declared_shape}"
                )
        self._batch_dim = actual_input_shape[0]

    def _validate_expected(
        self,
        expected_module: str | None,
        expected_input_hw: tuple[int, int] | None,
        expected_classes: Sequence[str] | None,
        expected_charset: str | None,
    ) -> None:
        if (
            expected_module is not None
            and _MODULE_ALIASES.get(self.meta.module, self.meta.module)
            != _MODULE_ALIASES.get(expected_module, expected_module)
        ):
            raise ContractMismatchError(
                f"module={self.meta.module!r} không khớp expected_module={expected_module!r}"
            )
        if expected_input_hw is not None and self.meta.input_hw != tuple(expected_input_hw):
            raise ContractMismatchError(
                f"input_hw={self.meta.input_hw} không khớp expected_input_hw={tuple(expected_input_hw)}"
            )
        if expected_classes is not None and self.meta.class_names != tuple(expected_classes):
            raise ContractMismatchError(
                f"class_names={self.meta.class_names} không khớp expected_classes={tuple(expected_classes)}"
            )
        if expected_charset is not None and self.meta.charset != expected_charset:
            raise ContractMismatchError("charset trong ModelMeta không khớp expected_charset")

    @property
    def providers(self) -> list[str]:
        getter = getattr(self.session, "get_providers", None)
        return list(getter()) if callable(getter) else []

    def warmup(self, n: int) -> None:
        if n < 0:
            raise ValueError("n phải >= 0")
        batch = np.zeros((1, 3, *self.meta.input_hw), dtype=np.float32)
        for _ in range(n):
            if len(self.output_names) == 1:
                self.run(batch)
            else:
                self.run_outputs(batch)

    def run(self, batch: np.ndarray) -> np.ndarray:
        if len(self.output_names) != 1:
            raise ContractMismatchError("Model có nhiều output; hãy dùng run_outputs()")
        return self.run_outputs(batch)[self.output_names[0]]

    def run_outputs(self, batch: np.ndarray) -> dict[str, np.ndarray]:
        """Run the graph and return every output by its ONNX graph name."""
        value = np.asarray(batch)
        if value.ndim != 4 or value.shape[0] < 1:
            raise ValueError(f"batch phải có shape (N, 3, H, W), nhận {value.shape}")
        if value.shape[1:] != (3, *self.meta.input_hw):
            raise ContractMismatchError(
                f"batch shape {value.shape} lệch model (N, 3, {self.meta.input_hw[0]}, {self.meta.input_hw[1]})"
            )
        if _is_int_dim(self._batch_dim) and value.shape[0] != int(self._batch_dim):
            raise ContractMismatchError(
                f"batch N={value.shape[0]} không khớp batch tĩnh ONNX N={self._batch_dim}"
            )
        results = self.session.run(
            list(self.output_names),
            {self.input_name: np.ascontiguousarray(value, dtype=np.float32)},
        )
        if len(results) != len(self.output_names):
            raise ContractMismatchError(
                f"ONNX trả về {len(results)} outputs, kỳ vọng {len(self.output_names)}"
            )
        outputs: dict[str, np.ndarray] = {}
        for name, result in zip(self.output_names, results):
            output = np.asarray(result)
            if output.ndim == 0 or output.shape[0] != value.shape[0]:
                raise ContractMismatchError(
                    f"ONNX output {name} batch={output.shape[0] if output.ndim else 0} "
                    f"không khớp input batch={value.shape[0]}"
                )
            expected_shape = self._output_shapes.get(name)
            if expected_shape is not None and not _shape_matches(expected_shape, output.shape):
                raise ContractMismatchError(
                    f"ONNX output {name} shape thực tế {output.shape} không khớp "
                    f"ModelMeta kỳ vọng {expected_shape}"
                )
            outputs[name] = output

        if self.meta.arch in {"ppocr", "lprnet"} and self.meta.charset:
            output = outputs[self.output_names[0]]
            expected_classes = len(self.meta.charset) + 1
            if output.ndim != 3 or output.shape[2] != expected_classes:
                raise ContractMismatchError(
                    f"m3_ocr output shape {output.shape} phải là (B,T,C) với rank 3 và "
                    f"trục cuối bằng len(charset)+1={expected_classes}"
                )
            min_timesteps = int((self.meta.postprocess or {}).get("min_timesteps", 1))
            if output.shape[1] < min_timesteps:
                raise ContractMismatchError(
                    f"m3_ocr output T={output.shape[1]} nhỏ hơn min_timesteps={min_timesteps}"
                )
        return outputs
