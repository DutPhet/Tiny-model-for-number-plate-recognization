"""Xác thực hợp đồng mô hình, sidecar `.meta.json` và chuỗi cung ứng `MANIFEST.sha256` (§2.2, §9.2)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jsonschema

from edge_alpr.types import PLATE_CHARSET


class ContractMismatchError(Exception):
    """Sidecar, tensor thực tế hoặc checksum lệch hợp đồng mô hình (§2.2, §4.2)."""


_VALID_LAYOUT_ACTIVATION: dict[str, str] = {
    "yolo_cxcywh_cls": "sigmoid",
    "ctc_probs_NTC": "softmax",
    "ctc_logits_TNC": "none",
}


@dataclass(frozen=True, slots=True)
class ModelMeta:
    """Nội dung sidecar `<name>.meta.json` (§2.2)."""

    schema_version: int
    module: str
    framework: dict[str, str]
    base_weights: str
    input: dict[str, Any]
    output: dict[str, Any]
    train_meta: dict[str, Any]
    onnx_sha256: str
    class_names: list[str] | None = None
    charset: str | None = None
    ocr: dict[str, Any] | None = None
    metrics: dict[str, Any] | None = None


def sha256_file(path: Path) -> str:
    """Tính SHA-256 cho tệp nhị phân theo từng khối."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_layout_activation(layout: str, score_activation: str) -> None:
    """Kiểm tra nhất quán giữa `output.layout` và `output.score_activation` (§2.2, §3.4C)."""
    expected = _VALID_LAYOUT_ACTIVATION.get(layout)
    if expected is None:
        raise ContractMismatchError(f"output.layout không được hỗ trợ: {layout!r}")
    if score_activation != expected:
        raise ContractMismatchError(
            f"output.score_activation={score_activation!r} không nhất quán với layout={layout!r} "
            f"(kỳ vọng {expected!r})"
        )


def load_model_meta(meta_path: Path, schema_path: Path | None = None) -> ModelMeta:
    """Đọc và xác thực tệp sidecar `.meta.json` (§2.2)."""
    if not meta_path.is_file():
        raise ContractMismatchError(f"Thiếu sidecar hợp đồng mô hình: {meta_path}")
    try:
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractMismatchError(f"Không thể đọc sidecar {meta_path}: {exc}") from exc

    if schema_path is not None:
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        try:
            jsonschema.validate(instance=raw, schema=schema)
        except jsonschema.ValidationError as exc:
            raise ContractMismatchError(f"Sidecar {meta_path} vi phạm lược đồ: {exc.message}") from exc

    module = raw.get("module")
    if module in ("m1_vehicle", "m2_plate") and "class_names" not in raw:
        raise ContractMismatchError(f"Sidecar {meta_path} ({module}) thiếu trường bắt buộc 'class_names'")
    if module == "m3_ocr":
        if "charset" not in raw:
            raise ContractMismatchError(f"Sidecar {meta_path} (m3_ocr) thiếu trường bắt buộc 'charset'")
        if "ocr" not in raw:
            raise ContractMismatchError(f"Sidecar {meta_path} (m3_ocr) thiếu trường bắt buộc 'ocr'")

    validate_layout_activation(raw["output"]["layout"], raw["output"]["score_activation"])

    return ModelMeta(
        schema_version=raw["schema_version"],
        module=raw["module"],
        framework=raw["framework"],
        base_weights=raw["base_weights"],
        input=raw["input"],
        output=raw["output"],
        train_meta=raw["train_meta"],
        onnx_sha256=raw["onnx_sha256"],
        class_names=raw.get("class_names"),
        charset=raw.get("charset"),
        ocr=raw.get("ocr"),
        metrics=raw.get("metrics"),
    )


def validate_model_contract(
    meta: ModelMeta,
    contract: dict[str, Any],
    actual_input_shape: tuple[int | str, ...] | None = None,
    actual_output_shape: tuple[int | str, ...] | None = None,
) -> None:
    """Đối chiếu sidecar `.meta.json` và hình dạng tensor thực tế với `model_contracts.json` (§2.2)."""
    validate_layout_activation(meta.output["layout"], meta.output["score_activation"])

    if meta.output["layout"] != contract.get("output_layout"):
        raise ContractMismatchError(
            f"{meta.module}: output.layout={meta.output['layout']!r} lệch hợp đồng {contract.get('output_layout')!r}"
        )

    expected_hw = tuple(contract["input_hw"])
    meta_shape = meta.input["shape"]
    if len(meta_shape) != 4 or tuple(meta_shape[2:4]) != expected_hw:
        raise ContractMismatchError(
            f"{meta.module}: input.shape={meta_shape} không khớp input_hw={expected_hw}"
        )

    if meta.module in ("m1_vehicle", "m2_plate"):
        if meta.class_names != contract.get("class_names"):
            raise ContractMismatchError(
                f"{meta.module}: class_names={meta.class_names} lệch hợp đồng {contract.get('class_names')}"
            )
    elif meta.module == "m3_ocr":
        if meta.charset != contract.get("charset", PLATE_CHARSET):
            raise ContractMismatchError(f"m3_ocr: charset={meta.charset!r} lệch hợp đồng")
        if meta.ocr is None or int(meta.ocr["ctc_steps"]) < int(contract.get("min_ctc_steps", 21)):
            raise ContractMismatchError(
                f"m3_ocr: số bước CTC phải >= {contract.get('min_ctc_steps', 21)} (§3.4A)"
            )

    if actual_input_shape is not None:
        if len(actual_input_shape) != 4 or tuple(actual_input_shape[2:4]) != expected_hw:
            raise ContractMismatchError(
                f"{meta.module}: tensor đầu vào ONNX {actual_input_shape} lệch hợp đồng {expected_hw}"
            )

    if actual_output_shape is not None:
        _validate_module_output_shape(meta.module, actual_output_shape, contract)


def _validate_module_output_shape(
    module: str,
    shape: tuple[int | str, ...],
    contract: dict[str, Any],
) -> None:
    """Kiểm tra hình dạng tensor đầu ra ONNX theo từng module (§3.1B, §3.3A, §3.4A).

    - m1_vehicle : (1, 10, 5040)  — 10 = 4 bbox + 1 obj + 6 cls; 5040 = grid anchors
    - m2_plate   : (B, 6, 2100)   — 6 = 4 bbox + 1 obj + 2 cls; 2100 anchors; 1 <= B <= K
    - m3_ocr     : (B, T, 32)     — 32 = 31 chars + 1 blank; T >= min_ctc_steps (default 21)
    """
    if len(shape) != 3:
        raise ContractMismatchError(
            f"{module}: tensor đầu ra ONNX {shape} phải có đúng 3 chiều"
        )

    if module == "m1_vehicle":
        # (1, 10, 5040): batch=1, channels=10, anchors=5040
        if shape[0] != 1:
            raise ContractMismatchError(
                f"m1_vehicle: batch đầu ra phải là 1, thực tế={shape[0]}"
            )
        if shape[1] != 10:
            raise ContractMismatchError(
                f"m1_vehicle: chiều thứ 2 phải là 10 (4+1+6 cls), thực tế={shape[1]}"
            )
        if shape[2] != 5040:
            raise ContractMismatchError(
                f"m1_vehicle: số anchor phải là 5040, thực tế={shape[2]}"
            )

    elif module == "m2_plate":
        # (B, 6, 2100): 6 = 4+1+2cls; B >= 1
        if shape[0] < 1:
            raise ContractMismatchError(
                f"m2_plate: batch đầu ra phải >= 1, thực tế={shape[0]}"
            )
        if shape[1] != 6:
            raise ContractMismatchError(
                f"m2_plate: chiều thứ 2 phải là 6 (4+1+2 cls), thực tế={shape[1]}"
            )
        if shape[2] != 2100:
            raise ContractMismatchError(
                f"m2_plate: số anchor phải là 2100, thực tế={shape[2]}"
            )

    elif module == "m3_ocr":
        # (B, T, 32): B >= 1, T >= min_ctc_steps, dim2 = 32 (31 chars + blank)
        if shape[0] < 1:
            raise ContractMismatchError(
                f"m3_ocr: batch đầu ra phải >= 1, thực tế={shape[0]}"
            )
        min_ctc = int(contract.get("min_ctc_steps", 21))
        if shape[1] < min_ctc:
            raise ContractMismatchError(
                f"m3_ocr: số bước CTC phải >= {min_ctc}, thực tế={shape[1]}"
            )
        if shape[2] != 32:
            raise ContractMismatchError(
                f"m3_ocr: chiều thứ 3 phải là 32 (31 ký tự + blank), thực tế={shape[2]}"
            )


def verify_manifest_sha256(manifest_path: Path, model_path: Path) -> str:
    """Kiểm tra tệp mô hình khớp `weights/MANIFEST.sha256` (§9.2)."""
    if not manifest_path.is_file():
        raise ContractMismatchError(f"Thiếu tệp MANIFEST.sha256: {manifest_path}")
    if not model_path.is_file():
        raise ContractMismatchError(f"Thiếu tệp mô hình: {model_path}")

    entries: dict[str, str] = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        if len(parts) < 2:
            continue
        digest, rel = parts[0].lower(), parts[1]
        entries[Path(rel).name] = digest

    expected = entries.get(model_path.name)
    if expected is None:
        raise ContractMismatchError(f"{model_path.name} không có trong {manifest_path}")

    actual = sha256_file(model_path).lower()
    if actual != expected:
        raise ContractMismatchError(
            f"Checksum không khớp cho {model_path}: thực tế={actual}, manifest={expected}"
        )
    return actual
