"""Small shared helpers for model exporters; safe to import without frameworks."""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]


def package_version(package: str = "edge-alpr") -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "5.1"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def onnx_graph_sha256(model: Any) -> str:
    """Hash graph/protobuf contents without metadata_props (avoids self-hash recursion)."""
    graph_only = copy.deepcopy(model)
    del graph_only.metadata_props[:]
    return hashlib.sha256(graph_only.SerializeToString()).hexdigest()


def training_metadata(module: str, config_path: Path, checkpoint: Path, *, run_dir: Path | None = None) -> dict[str, Any]:
    checkpoint_file = checkpoint
    if not checkpoint_file.is_file() and checkpoint_file.with_suffix(".pdparams").is_file():
        checkpoint_file = checkpoint_file.with_suffix(".pdparams")
    return {
        "module": module,
        "config": str(config_path.resolve()),
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": sha256_file(checkpoint_file) if checkpoint_file.is_file() else None,
        "run_dir": str(run_dir.resolve()) if run_dir is not None else None,
    }


def validate_sidecar(payload: dict[str, Any]) -> None:
    required = {"module", "arch", "input_hw", "input", "output", "preprocess", "postprocess", "onnx_sha256"}
    missing = required - payload.keys()
    if missing:
        raise ValueError(f"ONNX sidecar missing required fields: {', '.join(sorted(missing))}")
    if payload["module"] != "m3_ocr" or payload["arch"] != "ppocr":
        raise ValueError("PP-OCR sidecar module/arch must be m3_ocr/ppocr")
    if payload["input_hw"] != [48, 224] or payload.get("charset") != "0123456789ABCDEFGHKLMNPRSTUVXYZ":
        raise ValueError("PP-OCR sidecar input_hw/charset differs from the v5.1 contract")
    if payload.get("output_layout") != "ctc_probs_NTC":
        raise ValueError("PP-OCR sidecar output_layout must be ctc_probs_NTC")
    if payload["postprocess"].get("blank_idx") != 0 or payload["postprocess"].get("min_timesteps") != 21:
        raise ValueError("PP-OCR sidecar CTC settings differ from the v5.1 contract")
    pre = payload["preprocess"]
    inp = payload["input"]
    if "pad_value" in pre and "pad_value" in inp and pre["pad_value"] != inp["pad_value"]:
        raise ValueError(
            f"PP-OCR sidecar pad_value mismatch between preprocess ({pre['pad_value']!r}) and input ({inp['pad_value']!r})"
        )
    if "color_order" in pre and "color_order" in inp and pre["color_order"] != inp["color_order"]:
        raise ValueError(
            f"PP-OCR sidecar color_order mismatch between preprocess ({pre['color_order']!r}) and input ({inp['color_order']!r})"
        )
    if len(str(payload["onnx_sha256"])) != 64:
        raise ValueError("PP-OCR sidecar onnx_sha256 must be a SHA-256 hex digest")


def onnx_tensor_shape(dimensions: Any) -> list[int | str]:
    """Convert ONNX tensor dimension protos into fixed integers or symbols."""
    result: list[int | str] = []
    for index, dimension in enumerate(dimensions):
        if int(getattr(dimension, "dim_value", 0)) > 0:
            result.append(int(dimension.dim_value))
        else:
            result.append(str(dimension.dim_param or f"dynamic_{index}"))
    return result