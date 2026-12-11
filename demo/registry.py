"""Model presets, ONNX sidecar discovery, and validated runtime configuration."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import logging
import math
from pathlib import Path
from typing import Any, Literal

from edge_alpr.types import VEHICLE_CLASSES


Mode = Literal["traffic", "traffic_fullframe"]
TRAFFIC_MODES = ("traffic", "traffic_fullframe")
Provider = Literal["auto", "cuda", "cpu"]


@dataclass(frozen=True, slots=True)
class ModelArchitecture:
    module: str
    arch: str
    filename: str
    input_hw: tuple[int, int]
    runtime_module: str


ARCHITECTURES: dict[str, tuple[ModelArchitecture, ...]] = {
    "m1": (
        ModelArchitecture("m1", "yolo", "vehicle_yolo11n.onnx", (384, 640), "m1_vehicle"),
        ModelArchitecture("m1", "dfine", "vehicle_dfine_n.onnx", (640, 640), "m1_vehicle"),
    ),
    "m2": (
        ModelArchitecture("m2", "yolo", "plate_yolo11n.onnx", (384, 384), "m2_plate"),
    ),
    "m3": (
        ModelArchitecture("m3", "ppocr", "plate_rec_ppocrv5.onnx", (48, 224), "m3_ocr"),
        ModelArchitecture("m3", "lprnet", "plate_rec_lprnet.onnx", (24, 94), "m3_ocr"),
    ),
}

_MODULE_ALIASES = {
    "m1": "m1", "m1_vehicle": "m1",
    "m2": "m2", "m2_plate": "m2",
    "m3": "m3", "m3_ocr": "m3",
}
_DEFAULT_ARCH = {module: entries[0].arch for module, entries in ARCHITECTURES.items()}


@dataclass(frozen=True, slots=True)
class DemoPreset:
    preset_id: str
    label: str
    mode: Mode
    m1_arch: str = "yolo"
    m3_arch: str = "ppocr"


PRESETS: dict[str, DemoPreset] = {
    "yolo_ppocr": DemoPreset(
        "yolo_ppocr", "YOLO11n + PP-OCRv5 — Mặc định", "traffic", "yolo", "ppocr"
    ),
    "dfine_ppocr": DemoPreset(
        "dfine_ppocr", "D-FINE-N + PP-OCRv5 — So sánh M1", "traffic", "dfine", "ppocr"
    ),
    "yolo_lprnet": DemoPreset(
        "yolo_lprnet", "YOLO11n + LPRNet — So sánh M3", "traffic", "yolo", "lprnet"
    ),
    "dfine_lprnet": DemoPreset(
        "dfine_lprnet", "D-FINE-N + LPRNet — Thay thế đầy đủ", "traffic", "dfine", "lprnet"
    ),
}


@dataclass(slots=True)
class WeightCandidate:
    path: Path
    filename: str
    exists: bool
    meta_exists: bool
    module: str | None
    arch: str | None
    input_hw: tuple[int, int] | None
    size_mb: float | None
    is_default: bool
    status: Literal["ready", "missing_onnx", "missing_meta", "invalid_meta"]
    warning: str | None = None
    class_names: tuple[str, ...] | None = None
    charset: str | None = None


@dataclass(slots=True)
class DemoSelectionConfig:
    mode: Mode = "traffic"
    provider: Provider = "auto"
    view_mode: Literal["front", "rear", "both"] = "both"
    m1_arch: str = "yolo"
    m1_model_path: Path | None = None
    m1_conf: float = 0.35
    m2_model_path: Path | None = None
    m2_conf: float = 0.40
    m3_arch: str = "ppocr"
    m3_model_path: Path | None = None
    max_plate_batch: int | None = None
    blur_plates: bool = False
    single_image_mode: bool = False
    weights_dir: Path = Path("weights")
    base_config_path: Path = Path("configs/config.yaml")
    plate_rules_path: Path = Path("configs/plate_rules.yaml")
    full_frame_capture: bool = False
    preset_id: str | None = None


def _architecture(module: str, arch: str | None) -> ModelArchitecture:
    normalized_module = _MODULE_ALIASES.get(str(module).lower())
    if normalized_module is None:
        raise ValueError(f"Module không được hỗ trợ: {module!r}")
    chosen_arch = arch or _DEFAULT_ARCH[normalized_module]
    for model in ARCHITECTURES[normalized_module]:
        if model.arch == chosen_arch:
            return model
    supported = ", ".join(item.arch for item in ARCHITECTURES[normalized_module])
    raise ValueError(f"Kiến trúc {chosen_arch!r} không hợp lệ cho {normalized_module}; hỗ trợ: {supported}")


def _normalize_module(value: Any) -> str | None:
    return _MODULE_ALIASES.get(str(value).strip().lower()) if isinstance(value, str) else None


def _default_path(directory: Path, model: ModelArchitecture, *, warn: bool = True) -> Path:
    from edge_alpr.model_paths import default_weight_path

    preferred = directory / model.filename
    selected = default_weight_path(directory, model.module, model.arch)
    if warn and selected != preferred.resolve() and selected.is_file():
        logging.getLogger(__name__).warning(
            "Thiếu trọng số mặc định %s. Dùng trọng số tương thích %s", preferred, selected
        )
    return selected


def _is_default_path(path: Path) -> bool:
    return any(path == _default_path(path.parent, model, warn=False) for models in ARCHITECTURES.values() for model in models)


def _resolved_path(value: Path | str | None, module: str, arch: str, weights_dir: Path) -> Path:
    if value is None:
        return _default_path(weights_dir, _architecture(module, arch)).expanduser().resolve()
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    if path.is_file() or (path.parts and path.parts[0].lower() == weights_dir.name.lower()):
        return path.resolve()
    return (weights_dir / path).resolve()


def _read_metadata(sidecar: Path) -> tuple[dict[str, Any] | None, str | None]:
    try:
        # ModelMeta owns the canonical compatibility and schema validation rules.
        from edge_alpr.backend import ModelMeta

        parsed = ModelMeta.from_path(sidecar)
    except Exception as exc:
        return None, f"Metadata {sidecar.name} không hợp lệ: {exc}"
    normalized_module = _normalize_module(parsed.module)
    if normalized_module is None:
        return None, f"Module metadata không được hỗ trợ: {parsed.module!r}"
    if normalized_module == "m1" and parsed.class_names != VEHICLE_CLASSES:
        return None, (
            f"M1 class_names phải khớp chính xác {VEHICLE_CLASSES}, "
            f"nhận được {parsed.class_names!r}"
        )
    try:
        _architecture(normalized_module, parsed.arch)
    except ValueError as exc:
        return None, str(exc)
    return {
        "module": parsed.module,
        "arch": parsed.arch,
        "input_hw": parsed.input_hw,
        "class_names": parsed.class_names,
        "charset": parsed.charset,
    }, None


def inspect_weight_file(onnx_path: Path) -> WeightCandidate:
    """Inspect one ONNX file and its backend-convention ``.meta.json`` sidecar."""
    path = Path(onnx_path).expanduser().resolve()
    exists = path.is_file()
    sidecar = path.with_suffix(".meta.json")
    meta_exists = sidecar.is_file()
    size_mb = path.stat().st_size / (1024.0 * 1024.0) if exists else None
    metadata: dict[str, Any] | None = None
    warning: str | None = None
    if not exists:
        status: Literal["ready", "missing_onnx", "missing_meta", "invalid_meta"] = "missing_onnx"
        warning = f"Không tìm thấy tệp ONNX: {path}"
    elif not meta_exists:
        status = "missing_meta"
        warning = f"Thiếu metadata sidecar: {sidecar}"
    else:
        metadata, warning = _read_metadata(sidecar)
        status = "ready" if metadata is not None else "invalid_meta"
    return WeightCandidate(
        path=path,
        filename=path.name,
        exists=exists,
        meta_exists=meta_exists,
        module=metadata.get("module") if metadata else None,
        arch=metadata.get("arch") if metadata else None,
        input_hw=metadata.get("input_hw") if metadata else None,
        size_mb=size_mb,
        is_default=_is_default_path(path),
        status=status,
        warning=warning,
        class_names=metadata.get("class_names") if metadata else None,
        charset=metadata.get("charset") if metadata else None,
    )


def scan_weights_dir(weights_dir: Path) -> list[WeightCandidate]:
    """Inspect every ``*.onnx`` file under a weights directory, recursively."""
    directory = Path(weights_dir).expanduser()
    if not directory.is_dir():
        return []
    return [inspect_weight_file(path) for path in sorted(directory.rglob("*.onnx"), key=lambda item: str(item).lower())]


def list_candidates_for_module(
    weights_dir: Path, module: str, arch: str | None = None,
) -> list[WeightCandidate]:
    """Return matching weights with missing default entries placed before custom files."""
    normalized_module = _MODULE_ALIASES.get(str(module).lower())
    if normalized_module is None:
        raise ValueError(f"Module không được hỗ trợ: {module!r}")
    models = ARCHITECTURES[normalized_module]
    defaults = [model for model in models if arch is None or model.arch == arch]
    if arch is not None and not defaults:
        _architecture(normalized_module, arch)  # Raises a message listing supported architectures.
    entries = [inspect_weight_file(_default_path(Path(weights_dir), model)) for model in defaults]
    default_paths = {item.path for item in entries}
    custom = [
        candidate for candidate in scan_weights_dir(weights_dir)
        if _normalize_module(candidate.module) == normalized_module
        and (arch is None or candidate.arch == arch)
        and candidate.path not in default_paths
    ]
    return [*entries, *custom]


def selection_from_preset(
    preset_id: str, *, weights_dir: Path = Path("weights"), **overrides: Any,
) -> DemoSelectionConfig:
    try:
        preset = PRESETS[preset_id]
    except KeyError as exc:
        raise ValueError(f"Preset không được hỗ trợ: {preset_id!r}") from exc
    values: dict[str, Any] = {
        "preset_id": preset_id,
        "mode": preset.mode,
        "m1_arch": preset.m1_arch,
        "m3_arch": preset.m3_arch,
        "weights_dir": Path(weights_dir),
    }
    values.update(overrides)
    return DemoSelectionConfig(**values)


def _required_models(selection: DemoSelectionConfig) -> list[tuple[str, str]]:
    if selection.mode == "traffic_fullframe":
        return [("m2", "yolo"), ("m3", selection.m3_arch)]
    return [("m1", selection.m1_arch), ("m2", "yolo"), ("m3", selection.m3_arch)]


def validate_selection(
    selection: DemoSelectionConfig, *, check_files: bool = True,
) -> dict[str, Path]:
    """Validate selections and return resolved module paths before ONNX loading."""
    if selection.mode not in TRAFFIC_MODES:
        raise ValueError("Chế độ phải là 'traffic', 'traffic_fullframe'.")
    if selection.provider not in {"auto", "cuda", "cpu"}:
        raise ValueError("Provider phải là 'auto', 'cuda' hoặc 'cpu'.")
    if selection.view_mode not in {"front", "rear", "both"}:
        raise ValueError("Góc nhìn phải là 'front', 'rear' hoặc 'both'.")
    _architecture("m1", selection.m1_arch)
    _architecture("m3", selection.m3_arch)
    if selection.max_plate_batch is not None and (
        isinstance(selection.max_plate_batch, bool)
        or not isinstance(selection.max_plate_batch, int)
        or not 1 <= selection.max_plate_batch <= 16
    ):
        raise ValueError("max_plate_batch phải là số nguyên trong khoảng 1..16 hoặc để trống.")
    for name, value in (("m1_conf", selection.m1_conf), ("m2_conf", selection.m2_conf)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or not 0 <= value <= 1:
            raise ValueError(f"{name} phải là số hữu hạn trong khoảng [0, 1].")

    paths: dict[str, Path] = {}
    for module, arch in _required_models(selection):
        model = _architecture(module, arch)
        selected_path = getattr(selection, f"{module}_model_path")
        path = _resolved_path(selected_path, module, arch, Path(selection.weights_dir))
        if not check_files:
            paths[module] = path
            continue
        candidate = inspect_weight_file(path)
        if candidate.status == "missing_onnx":
            raise ValueError(f"Thiếu trọng số ONNX bắt buộc cho {module.upper()}: {path}")
        if candidate.status == "missing_meta":
            raise ValueError(f"Thiếu sidecar metadata bắt buộc cho {module.upper()}: {path.with_suffix('.meta.json')}")
        if candidate.status == "invalid_meta":
            raise ValueError(f"Metadata không hợp lệ cho {module.upper()} ({path.name}): {candidate.warning}")
        actual_module = _normalize_module(candidate.module)
        if actual_module != module:
            raise ValueError(
                f"Tệp {path.name} khai báo module {candidate.module!r}, không khớp {model.runtime_module!r} của {module.upper()}."
            )
        if candidate.arch != arch:
            raise ValueError(
                f"Kiến trúc đã chọn {arch!r} cho {module.upper()} mâu thuẫn với metadata arch={candidate.arch!r} trong {path.name}."
            )
        if candidate.input_hw != model.input_hw:
            raise ValueError(
                f"Kích thước input metadata {candidate.input_hw} trong {path.name} không khớp "
                f"hợp đồng {module.upper()} {arch}: {model.input_hw}."
            )
        paths[module] = path
    return paths


def build_runtime_config(selection: DemoSelectionConfig, *, validate_models: bool = True) -> Any:
    """Load a fresh validated config and apply every selected demo option."""
    from edge_alpr.config import AlprConfig, compute_config_sha256, load_config

    selected_paths = validate_selection(selection, check_files=validate_models)
    loaded = load_config(
        Path(selection.base_config_path).expanduser().resolve(),
        Path(selection.plate_rules_path).expanduser().resolve(),
    )
    inference = deepcopy(loaded.inference)
    inference["app"]["mode"] = selection.mode
    inference["runtime"]["provider"] = selection.provider
    inference["camera"]["view_mode"] = selection.view_mode
    inference["m1"].update({
        "arch": selection.m1_arch,
        "input_hw": list(_architecture("m1", selection.m1_arch).input_hw),
        "score_floor": float(selection.m1_conf),
    })
    if selection.m1_arch == "dfine":
        inference["m1"].update({
            "track_floor": 0.22,
            "max_det": 40,
            "class_agnostic_nms_iou": 0.65,
            "per_class_track_floor": {"truck": 0.50, "bus": 0.50},
            "per_class_high_thresh": {
                "car": min(1.0, float(selection.m1_conf) + 0.03),
                "motorcycle": float(selection.m1_conf),
                "truck": max(0.70, float(selection.m1_conf)),
                "bus": max(0.70, float(selection.m1_conf)),
            },
        })
        if selection.max_plate_batch is None:
            inference["dispatcher"]["max_plate_batch"] = 4
    inference["m2"]["score_thresh"] = float(selection.m2_conf)
    inference["m3"].update({
        "arch": selection.m3_arch,
        "input_hw": list(_architecture("m3", selection.m3_arch).input_hw),
    })
    if selection.max_plate_batch is not None:
        inference["dispatcher"]["max_plate_batch"] = int(selection.max_plate_batch)
    inference["privacy"]["blur_plates"] = bool(selection.blur_plates)
    for module, arch in (("m1", selection.m1_arch), ("m2", "yolo"),
                         ("m3", selection.m3_arch)):
        selected_value = getattr(selection, f"{module}_model_path")
        inference[module]["model_path"] = str(
            selected_paths.get(module) or _resolved_path(
                selected_value, module, arch, Path(selection.weights_dir)
            )
        )
    if selection.single_image_mode and selection.mode == "traffic":
        inference["tracker"]["min_hits"] = 1
        inference["voting"]["lock_min_votes"] = 1
        if selection.full_frame_capture:
            inference["camera"]["capture_polygon"] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]

    digest = compute_config_sha256(inference, loaded.model_contracts, loaded.plate_rules)
    return AlprConfig(
        inference=inference,
        model_contracts=deepcopy(loaded.model_contracts),
        plate_rules=deepcopy(loaded.plate_rules),
        config_sha256=digest,
        config_dir=loaded.config_dir,
    )


__all__ = [
    "ARCHITECTURES", "PRESETS", "DemoPreset", "DemoSelectionConfig", "ModelArchitecture",
    "WeightCandidate", "build_runtime_config", "inspect_weight_file", "list_candidates_for_module",
    "scan_weights_dir", "selection_from_preset", "validate_selection",
]
