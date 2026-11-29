"""Generate YOLO M2 ROI images with the same ROI crop and letterbox as serving (§6.3)."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np

try:
    from ._common import (
        REPO_ROOT,
        configure_cli_encoding,
        ensure_empty_or_new_dir,
        iter_vehicle_plate_pairs,
        json_with_sha256,
        load_json,
        records_for_split,
        resolve_data_path,
        sha256_bytes,
        write_json,
    )
except ImportError:  # ``python scripts/make_m2_dataset.py``
    from _common import (
        REPO_ROOT,
        configure_cli_encoding,
        ensure_empty_or_new_dir,
        iter_vehicle_plate_pairs,
        json_with_sha256,
        load_json,
        records_for_split,
        resolve_data_path,
        sha256_bytes,
        write_json,
    )

from edge_alpr.config import load_config
from edge_alpr.postprocess import letterbox
from edge_alpr.roi import extract_plate_search_roi
from edge_alpr.types import PLATE_LAYOUTS


LOGGER = logging.getLogger("make_m2_dataset")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sinh ảnh ROI 320x320/nhãn YOLO M2 theo đúng preprocessing khi serve (§6.3).")
    parser.add_argument("--split", type=Path, required=True, help="Split JSON chứa cặp vehicle/plate GT và tùy chọn box M1.")
    parser.add_argument("--config-dir", type=Path, default=REPO_ROOT / "configs")
    parser.add_argument("--profile", type=str, default=None, help="Profile thiết bị ghi đè roi.per_class/hood cutoff.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Thư mục mới hoặc rỗng để sinh train/val/test.")
    parser.add_argument("--box-sources", nargs="+", choices=("gt_jitter", "m1_pred", "hood_clipped"),
                        default=("gt_jitter", "m1_pred", "hood_clipped"),
                        help="Các phân phối hộp xe đưa vào ROI; nguồn M1 được bỏ qua nếu record không có box dự đoán.")
    parser.add_argument("--gt-jitter-count", type=int, default=1, help="Số jitter GT mỗi cặp (±10%% tâm, ±15%% kích thước).")
    parser.add_argument("--seed", type=int, default=0, help="Seed tái lập jitter GT.")
    parser.add_argument("--allow-processed", action="store_true", help="Cho phép ghi vào data/processed (mặc định bị chặn).")
    return parser


def _meta_m2():
    return SimpleNamespace(input={"shape": [1, 3, 320, 320], "pad_value": 114})


def _layout_id(row: dict[str, Any]) -> int:
    value = row.get("plate_layout", row.get("layout", row.get("plate_class", row.get("plate_cls_id", row.get("class_name", row.get("class"))))))
    if value in PLATE_LAYOUTS:
        return PLATE_LAYOUTS.index(value)
    if isinstance(value, (int, np.integer)) and 0 <= int(value) < len(PLATE_LAYOUTS):
        return int(value)
    if isinstance(value, str) and value.strip().isdigit() and int(value) < len(PLATE_LAYOUTS):
        return int(value)
    raise ValueError(f"Plate GT record needs plate_layout in {PLATE_LAYOUTS}, got {value!r}.")


def _vehicle_class(row: dict[str, Any]) -> str:
    value = row.get("vehicle_class")
    if value not in {"motorcycle", "car", "van_pickup", "truck", "bus", "three_wheeler"}:
        raise ValueError(f"Vehicle GT record needs a known vehicle_class, got {value!r}.")
    return str(value)


def _predicted_box(row: dict[str, Any]) -> tuple[float, float, float, float] | None:
    for key in ("m1_box_xyxy", "m1_prediction_box_xyxy", "predicted_vehicle_box_xyxy", "vehicle_pred_box_xyxy"):
        value = row.get(key)
        if isinstance(value, (tuple, list)) and len(value) == 4:
            box = np.asarray(value, dtype=np.float64)
            if np.isfinite(box).all() and box[2] > box[0] and box[3] > box[1]:
                return tuple(float(v) for v in box)
    prediction = row.get("m1_prediction")
    if isinstance(prediction, dict):
        value = prediction.get("box_xyxy")
        if isinstance(value, (tuple, list)) and len(value) == 4:
            return tuple(float(v) for v in value)
    return None


def _jitter_box(box: tuple[float, float, float, float], rng: np.random.Generator) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2 + rng.uniform(-0.10, 0.10) * width, (y1 + y2) / 2 + rng.uniform(-0.10, 0.10) * height
    width *= rng.uniform(0.85, 1.15)
    height *= rng.uniform(0.85, 1.15)
    return (cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2)


def _vehicle_rows(record: dict[str, Any]) -> list[dict[str, Any]]:
    grouped: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
    for pair in iter_vehicle_plate_pairs(record):
        key = (pair.get("frame_path"), pair["vehicle_class"], tuple(pair["vehicle_box_xyxy"]))
        if key not in grouped:
            grouped[key] = {**pair, "plates": []}
        grouped[key]["plates"].append({
            "box": tuple(pair["plate_box_xyxy"]),
            "layout_id": _layout_id(pair),
        })
    return list(grouped.values())


def _make_variants(vehicle: dict[str, Any], sources: list[str], jitter_count: int,
                   hood_ratio: float, frame_h: int, rng: np.random.Generator,
                   *, split: str) -> list[tuple[str, tuple[float, float, float, float]]]:
    gt = tuple(float(v) for v in vehicle["vehicle_box_xyxy"])
    predicted = _predicted_box(vehicle)
    # Validation/test should represent serve-time boxes, without synthetic GT
    # jitter. When M1 predictions are absent, retain an exact GT ROI as fallback.
    if split != "train":
        return [("m1_pred", predicted)] if predicted is not None else [("gt", gt)]
    result: list[tuple[str, tuple[float, float, float, float]]] = []
    if "gt_jitter" in sources:
        result.extend((f"gt_jitter_{index}", _jitter_box(gt, rng)) for index in range(jitter_count))
    if "m1_pred" in sources and predicted is not None:
        result.append(("m1_pred", predicted))
    if "hood_clipped" in sources:
        base = predicted or gt
        clipped = (base[0], base[1], base[2], min(base[3], hood_ratio * frame_h))
        if clipped[3] > clipped[1]:
            result.append(("hood_clipped", clipped))
    return result


def generate_dataset(split_payload: dict[str, Any], *, split_path: Path, config: dict[str, Any],
                     out_dir: Path, seed: int = 0, box_sources: list[str] | None = None,
                     gt_jitter_count: int = 1, allow_processed: bool = False) -> dict[str, Any]:
    if gt_jitter_count < 1:
        raise ValueError("gt_jitter_count must be >= 1")
    sources = list(box_sources or ("gt_jitter", "m1_pred", "hood_clipped"))
    out_dir = ensure_empty_or_new_dir(out_dir, allow_processed=allow_processed)
    roi_config = config.get("roi", {}).get("per_class", {})
    hood_ratio = float(config.get("m1", {}).get("hood_cutoff_ratio", 0.79))
    rng = np.random.default_rng(seed)
    samples: list[dict[str, Any]] = []
    counts = {split: 0 for split in ("train", "val", "test")}
    meta = _meta_m2()
    for split in ("train", "val", "test"):
        (out_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (out_dir / split / "labels").mkdir(parents=True, exist_ok=True)

    for split in ("train", "val", "test"):
        for record_index, record in enumerate(records_for_split(split_payload, split)):
            for vehicle_index, vehicle in enumerate(_vehicle_rows(record)):
                frame_ref = vehicle.get("frame_path")
                if not frame_ref:
                    raise ValueError(f"{split} row #{record_index} is missing frame_path/image_path.")
                frame_path = resolve_data_path(frame_ref, manifest_path=split_path)
                frame = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
                if frame is None:
                    raise ValueError(f"Cannot read frame: {frame_path}")
                frame_h, frame_w = frame.shape[:2]
                cls = _vehicle_class(vehicle)
                class_cfg = roi_config.get(cls)
                if not isinstance(class_cfg, dict):
                    raise ValueError(f"Missing roi.per_class.{cls} in inference config/profile.")
                trim = float(class_cfg["top_trim_ratio"])
                pad = float(class_cfg["pad_ratio"])
                variants = _make_variants(vehicle, sources, gt_jitter_count, hood_ratio, frame_h, rng,
                                          split=split)
                for variant_index, (source_kind, vehicle_box) in enumerate(variants):
                    roi, (rx1, ry1, rx2, ry2) = extract_plate_search_roi(
                        frame, vehicle_box, trim, pad,
                    )
                    if roi.size == 0:
                        continue
                    boxed, lb = letterbox(roi, meta)
                    labels: list[str] = []
                    for plate in vehicle["plates"]:
                        px1, py1, px2, py2 = plate["box"]
                        local = np.asarray([px1 - rx1, py1 - ry1, px2 - rx1, py2 - ry1], dtype=np.float32)
                        local[[0, 2]] = np.clip(local[[0, 2]], 0.0, float(roi.shape[1]))
                        local[[1, 3]] = np.clip(local[[1, 3]], 0.0, float(roi.shape[0]))
                        if local[2] <= local[0] or local[3] <= local[1]:
                            continue
                        model = local.copy()
                        model[[0, 2]] = model[[0, 2]] * lb.scale + lb.pad_x
                        model[[1, 3]] = model[[1, 3]] * lb.scale + lb.pad_y
                        center_x = ((model[0] + model[2]) * 0.5) / 320.0
                        center_y = ((model[1] + model[3]) * 0.5) / 320.0
                        width = (model[2] - model[0]) / 320.0
                        height = (model[3] - model[1]) / 320.0
                        labels.append(
                            f"{plate['layout_id']} {center_x:.8f} {center_y:.8f} {width:.8f} {height:.8f}"
                        )
                    if not labels:
                        LOGGER.warning("No visible plate GT after ROI crop: %s (%s)", frame_path, source_kind)
                        continue
                    stem_seed = f"{split}|{record_index}|{vehicle_index}|{variant_index}|{source_kind}"
                    stem = hashlib.sha1(stem_seed.encode("utf-8")).hexdigest()[:16]
                    split_dir = out_dir / split
                    image_dir, label_dir = split_dir / "images", split_dir / "labels"
                    image_dir.mkdir(parents=True, exist_ok=True)
                    label_dir.mkdir(parents=True, exist_ok=True)
                    image_name = f"m2_{stem}.jpg"
                    encoded_ok, encoded = cv2.imencode(".jpg", boxed, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    if not encoded_ok:
                        raise ValueError(f"Cannot encode generated M2 image for {frame_path}.")
                    image_bytes = encoded.tobytes()
                    image_path = image_dir / image_name
                    label_path = label_dir / f"{Path(image_name).stem}.txt"
                    if image_path.exists() or label_path.exists():
                        raise FileExistsError(f"Generated sample already exists: {image_path}")
                    image_path.write_bytes(image_bytes)
                    label_bytes = ("\n".join(labels) + "\n").encode("utf-8")
                    label_path.write_bytes(label_bytes)
                    samples.append({
                        "split": split,
                        "image": image_path.relative_to(out_dir).as_posix(),
                        "label": label_path.relative_to(out_dir).as_posix(),
                        "source_frame": str(frame_path),
                        "source_kind": source_kind,
                        "group_id": record.get("group_id", "default"),
                        "image_sha256": sha256_bytes(image_bytes),
                        "label_sha256": sha256_bytes(label_bytes),
                    })
                    counts[split] += 1

    if not samples:
        raise ValueError("No M2 samples were generated; check input GT, paths and requested box sources.")
    data_yaml = (
        f"path: {json.dumps(out_dir.as_posix(), ensure_ascii=False)}\n"
        "train: train/images\n"
        "val: val/images\n"
        "test: test/images\n"
        "nc: 2\n"
        "names: [plate_1line, plate_2line]\n"
    )
    data_yaml_bytes = data_yaml.encode("utf-8")
    (out_dir / "data.yaml").write_bytes(data_yaml_bytes)
    manifest = json_with_sha256({
        "schema_version": 3,
        "module": "m2_plate",
        "seed": int(seed),
        "source_split_sha256": split_payload.get("sha256"),
        "input_size": [320, 320],
        "data_yaml_sha256": sha256_bytes(data_yaml_bytes),
        "samples": samples,
    })
    write_json(out_dir / "manifest.json", manifest, refuse_existing=True)
    return {"manifest": manifest, "counts": counts, "out_dir": out_dir}


def main() -> int:
    configure_cli_encoding()
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    LOGGER.info("seed=%d box_sources=%s", args.seed, args.box_sources)
    try:
        split_payload = load_json(args.split)
        config = load_config(args.config_dir, profile=args.profile).inference
        result = generate_dataset(
            split_payload,
            split_path=args.split,
            config=config,
            out_dir=args.out_dir,
            seed=args.seed,
            box_sources=args.box_sources,
            gt_jitter_count=args.gt_jitter_count,
            allow_processed=args.allow_processed,
        )
        LOGGER.info("Generated M2 samples train=%d val=%d test=%d at %s; manifest_sha256=%s",
                    *(result["counts"][split] for split in ("train", "val", "test")),
                    result["out_dir"], result["manifest"]["sha256"])
        return 0
    except (OSError, ValueError, TypeError, KeyError) as exc:
        LOGGER.error("M2 dataset generation failed: %s", exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
