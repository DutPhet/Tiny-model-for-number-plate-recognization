"""Resolve canonical runtime ONNX filenames."""

from __future__ import annotations

from pathlib import Path


_WEIGHT_CANDIDATES: dict[tuple[str, str], tuple[str, ...]] = {
    ("m1", "yolo"): ("vehicle_yolo11n.onnx",),
    ("m1", "dfine"): ("vehicle_dfine_n.onnx",),
    ("m2", "yolo"): ("plate_yolo11n.onnx",),
    ("m3", "ppocr"): ("plate_rec_ppocrv5.onnx",),
    ("m3", "lprnet"): ("plate_rec_lprnet.onnx",),
}


def default_weight_path(weights_dir: str | Path, module: str, arch: str) -> Path:
    """Return the first existing default weight, or the preferred filename if missing."""
    aliases = {"m1_vehicle": "m1", "m2_plate": "m2", "m3_ocr": "m3"}
    module = aliases.get(module, module)
    arch = "yolo" if arch == "auto" and module in {"m1", "m2"} else ("ppocr" if arch == "auto" and module == "m3" else arch)
    try:
        candidates = _WEIGHT_CANDIDATES[(module, arch)]
    except KeyError as exc:
        raise ValueError(f"Unsupported module/architecture: {module}/{arch}") from exc
    root = Path(weights_dir).expanduser()
    for filename in candidates:
        candidate = root / filename
        if candidate.is_file():
            return candidate.resolve()
    return (root / candidates[0]).resolve()


__all__ = ["default_weight_path"]
