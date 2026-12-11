"""Shared D-FINE dataset, preprocessing and checkpoint helpers for M1."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import sys
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from edge_alpr.backend import letterbox_image
from edge_alpr.types import VEHICLE_CLASSES


DFINE_INPUT_HW = (640, 640)
DFINE_NUM_QUERIES = 300
DEFAULT_PRETRAINED = "ustc-community/dfine-nano-coco"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass(frozen=True)
class YoloRecord:
    image_path: Path
    label_path: Path


def _resolve_yaml_path(value: str | Path, base: Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def _class_names(value: Any) -> tuple[str, ...]:
    if isinstance(value, list):
        names = tuple(str(item) for item in value)
    elif isinstance(value, Mapping):
        try:
            names = tuple(str(value[index] if index in value else value[str(index)]) for index in range(len(value)))
        except (KeyError, TypeError) as exc:
            raise ValueError("data.yaml names phải là danh sách hoặc mapping ID số liên tục") from exc
    else:
        raise ValueError("data.yaml cần trường names là danh sách hoặc mapping")
    if names != VEHICLE_CLASSES:
        raise ValueError(f"M1 cần đúng thứ tự 4 lớp {list(VEHICLE_CLASSES)}, nhận {list(names)}")
    return names


def read_data_yaml(data_yaml: str | Path) -> tuple[Path, tuple[str, ...]]:
    """Read the shared YOLO M1 data.yaml and validate its class contract."""
    path = Path(data_yaml).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy data.yaml: {path}")
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except yaml.YAMLError as exc:
        raise ValueError(f"data.yaml không hợp lệ: {exc}") from exc
    if not isinstance(value, Mapping):
        raise ValueError("data.yaml phải là YAML mapping")
    names = _class_names(value.get("names"))
    root_value = value.get("path", path.parent)
    root = _resolve_yaml_path(root_value, path.parent)
    for split in ("train", "val"):
        split_value = value.get(split, Path("images") / split)
        values = split_value if isinstance(split_value, list) else [split_value]
        if not values:
            raise ValueError(f"data.yaml {split} không được rỗng")
        for split_item in values:
            image_source = _resolve_yaml_path(split_item, root)
            if image_source.is_file() and image_source.suffix.lower() == ".txt":
                continue
            if not image_source.is_dir():
                raise FileNotFoundError(f"Thiếu thư mục ảnh hoặc danh sách ảnh {split}: {image_source}")
            layouts = (
                ((root / "images" / split).resolve(), root / "labels" / split),
                ((root / split / "images").resolve(), root / split / "labels"),
            )
            matching = next(((images, labels) for images, labels in layouts if image_source == images), None)
            if matching is None:
                expected = [str(images) for images, _labels in layouts]
                raise ValueError(f"{split} phải dùng một trong các thư mục ảnh {expected}, nhận {image_source}")
            _image_dir, label_dir = matching
            if not label_dir.is_dir():
                raise FileNotFoundError(f"Thiếu thư mục nhãn {split}: {label_dir}")
    return root, names


def read_yolo_split(data_yaml: str | Path, split: str) -> list[YoloRecord]:
    """Return image/label pairs from the existing YOLO train or val split."""
    if split not in {"train", "val"}:
        raise ValueError("split phải là train hoặc val")
    data_path = Path(data_yaml).expanduser().resolve()
    value = yaml.safe_load(data_path.read_text(encoding="utf-8-sig"))
    root, _ = read_data_yaml(data_path)
    split_value = value.get(split, Path("images") / split)
    split_values = split_value if isinstance(split_value, list) else [split_value]
    image_paths: list[Path] = []
    for split_item in split_values:
        source = _resolve_yaml_path(split_item, root)
        if source.is_dir():
            image_paths.extend(
                path.resolve() for path in source.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            )
        elif source.is_file() and source.suffix.lower() == ".txt":
            for line in source.read_text(encoding="utf-8-sig").splitlines():
                item = Path(line.strip()).expanduser()
                if not line.strip():
                    continue
                image_path = item.resolve() if item.is_absolute() else (source.parent / item).resolve()
                if not image_path.is_file():
                    fallback = (root / item).resolve()
                    if fallback.is_file():
                        image_path = fallback
                image_paths.append(image_path)
        else:
            raise FileNotFoundError(f"Thiếu split ảnh {split}: {source}")
    records: list[YoloRecord] = []
    for image_path in sorted(set(image_paths)):
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_SUFFIXES:
            raise FileNotFoundError(f"Ảnh trong split {split} không tồn tại/không hợp lệ: {image_path}")
        parts = list(image_path.parts)
        reverse_index = next((index for index, part in enumerate(reversed(parts)) if part.lower() == "images"), None)
        if reverse_index is None:
            raise ValueError(f"Không suy ra được thư mục labels từ đường dẫn ảnh: {image_path}")
        image_index = len(parts) - 1 - reverse_index
        parts[image_index] = "labels"
        label_path = Path(*parts).with_suffix(".txt")
        records.append(YoloRecord(image_path, label_path))
    if not records:
        raise ValueError(f"Split {split} không có ảnh trong {data_path}")
    for record in records:
        if not record.label_path.is_file():
            # An absent YOLO label is a valid negative image, matching Ultralytics.
            continue
        _read_yolo_label(record.label_path)
    return records


def _read_yolo_label(path: Path) -> tuple[np.ndarray, np.ndarray]:
    classes: list[int] = []
    boxes: list[list[float]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"{path}:{line_no}: cần class_id cx cy width height")
        try:
            raw_class = float(fields[0])
            values = [float(item) for item in fields[1:]]
        except ValueError as exc:
            raise ValueError(f"{path}:{line_no}: nhãn phải là số") from exc
        if not math.isfinite(raw_class) or not raw_class.is_integer() or not 0 <= int(raw_class) < len(VEHICLE_CLASSES):
            raise ValueError(f"{path}:{line_no}: class_id ngoài [0, 3]")
        if not all(math.isfinite(item) and 0.0 <= item <= 1.0 for item in values):
            raise ValueError(f"{path}:{line_no}: cx, cy, width, height phải hữu hạn và thuộc [0, 1]")
        if values[2] <= 0.0 or values[3] <= 0.0:
            raise ValueError(f"{path}:{line_no}: width và height phải dương")
        classes.append(int(raw_class))
        boxes.append(values)
    return np.asarray(classes, dtype=np.int64), np.asarray(boxes, dtype=np.float32).reshape(-1, 4)


def load_yolo_targets(path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not path.is_file():
        return np.empty((0,), dtype=np.int64), np.empty((0, 4), dtype=np.float32)
    return _read_yolo_label(path)


def prepare_dfine_image_and_targets(
    image_bgr: np.ndarray,
    class_ids: np.ndarray,
    boxes_cxcywh: np.ndarray,
    *,
    augment: bool = False,
    rng: random.Random | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Letterbox BGR image with the runtime helper and map YOLO boxes to normalized canvas boxes."""
    image = np.asarray(image_bgr).copy()
    classes = np.asarray(class_ids, dtype=np.int64).copy()
    boxes = np.asarray(boxes_cxcywh, dtype=np.float32).reshape(-1, 4).copy()
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image_bgr phải có shape (H, W, 3)")
    if classes.shape != (len(boxes),):
        raise ValueError("class_ids và boxes_cxcywh phải có số lượng bằng nhau")
    rng = rng or random
    if augment:
        if rng.random() < 0.5:
            image = cv2.flip(image, 1)
            boxes[:, 0] = 1.0 - boxes[:, 0]
        alpha = rng.uniform(0.90, 1.10)
        beta = rng.uniform(-10.0, 10.0)
        image = np.clip(image.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(np.uint8)

    tensor, letterbox = letterbox_image(image, DFINE_INPUT_HW, pad_value=114)
    original_h, original_w = letterbox.orig_hw
    scale = np.float32(letterbox.scale)
    if len(boxes):
        cx, cy, width, height = boxes.T
        x1 = np.clip((cx - width * 0.5) * original_w, 0.0, float(original_w))
        y1 = np.clip((cy - height * 0.5) * original_h, 0.0, float(original_h))
        x2 = np.clip((cx + width * 0.5) * original_w, 0.0, float(original_w))
        y2 = np.clip((cy + height * 0.5) * original_h, 0.0, float(original_h))
        x1 = (x1 * scale + letterbox.pad_x) / DFINE_INPUT_HW[1]
        x2 = (x2 * scale + letterbox.pad_x) / DFINE_INPUT_HW[1]
        y1 = (y1 * scale + letterbox.pad_y) / DFINE_INPUT_HW[0]
        y2 = (y2 * scale + letterbox.pad_y) / DFINE_INPUT_HW[0]
        out_w = np.maximum(0.0, x2 - x1)
        out_h = np.maximum(0.0, y2 - y1)
        valid = (out_w > 0.0) & (out_h > 0.0)
        boxes = np.column_stack(((x1 + x2) * 0.5, (y1 + y2) * 0.5, out_w, out_h)).astype(np.float32)
        boxes, classes = boxes[valid], classes[valid]
    return np.ascontiguousarray(tensor, dtype=np.float32), classes, boxes


def import_dfine_model_class() -> Any:
    try:
        from transformers import DFineForObjectDetection
    except ImportError as exc:
        raise RuntimeError(
            "Fine-tune/export D-FINE cần PyTorch và Transformers có DFineForObjectDetection "
            "(pip install 'transformers>=4.56' torch)"
        ) from exc
    return DFineForObjectDetection


def build_dfine_model(pretrained: str | Path = DEFAULT_PRETRAINED, *, local_files_only: bool = False) -> Any:
    model_class = import_dfine_model_class()
    model = model_class.from_pretrained(
        str(pretrained),
        num_labels=len(VEHICLE_CLASSES),
        id2label={index: name for index, name in enumerate(VEHICLE_CLASSES)},
        label2id={name: index for index, name in enumerate(VEHICLE_CLASSES)},
        ignore_mismatched_sizes=True,
        local_files_only=local_files_only,
    )
    return model


def save_dfine_checkpoint(model: Any, output_dir: str | Path, *, metadata: Mapping[str, Any] | None = None) -> Path:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output, safe_serialization=False)
    info = {
        "arch": "dfine",
        "module": "m1_vehicle",
        "class_names": list(VEHICLE_CLASSES),
        "input_hw": list(DFINE_INPUT_HW),
        **dict(metadata or {}),
    }
    (output / "dfine_meta.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output


def load_dfine_checkpoint(path: str | Path) -> Any:
    source = Path(path).expanduser()
    if not source.is_dir():
        raise FileNotFoundError(f"Checkpoint D-FINE phải là thư mục save_pretrained: {source}")
    metadata_path = source / "dfine_meta.json"
    if metadata_path.is_file():
        info = json.loads(metadata_path.read_text(encoding="utf-8"))
        if info.get("arch") != "dfine" or tuple(info.get("class_names", ())) != VEHICLE_CLASSES:
            raise ValueError(f"Checkpoint không khớp hợp đồng D-FINE/M1: {source}")
    model_class = import_dfine_model_class()
    return model_class.from_pretrained(source, local_files_only=True)


__all__ = [
    "DEFAULT_PRETRAINED", "DFINE_INPUT_HW", "DFINE_NUM_QUERIES", "YoloRecord",
    "build_dfine_model", "load_dfine_checkpoint", "load_yolo_targets",
    "prepare_dfine_image_and_targets", "read_data_yaml", "read_yolo_split",
    "save_dfine_checkpoint",
]
