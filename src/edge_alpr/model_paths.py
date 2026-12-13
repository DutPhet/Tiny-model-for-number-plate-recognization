"""Resolve canonical runtime ONNX filenames."""

from __future__ import annotations

from pathlib import Path
from typing import Any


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


def apply_dfine_runtime_overrides(inference: dict[str, Any], *, score_floor: float | None = None) -> dict[str, Any]:
    """Apply the shared D-FINE tracking/detection policy to one config copy."""
    m1 = inference.setdefault("m1", {})
    if score_floor is not None:
        m1["score_floor"] = float(score_floor)
    confidence = float(m1.get("score_floor", 0.35))
    m1.update({
        "arch": "dfine",
        "input_hw": [640, 640],
        "track_floor": 0.22,
        "max_det": 40,
        "class_agnostic_nms_iou": 0.65,
        "per_class_track_floor": {"truck": 0.50, "bus": 0.50},
        "per_class_high_thresh": {
            "car": min(1.0, confidence + 0.03),
            "motorcycle": confidence,
            "truck": max(0.70, confidence),
            "bus": max(0.70, confidence),
        },
    })
    dispatcher = inference.setdefault("dispatcher", {})
    if dispatcher.get("max_plate_batch") is None:
        dispatcher["max_plate_batch"] = 4
    return inference


__all__ = ["apply_dfine_runtime_overrides", "default_weight_path"]
