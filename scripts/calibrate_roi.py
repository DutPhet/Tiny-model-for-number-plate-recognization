"""Calibrate per-class ROI trims and padding from train GT pairs (§3.2D, §6.3)."""

from __future__ import annotations

import argparse
import logging
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    from ._common import REPO_ROOT, box_xyxy, configure_cli_encoding, iter_vehicle_plate_pairs, load_json, records_for_split, resolve_data_path, write_profile
except ImportError:  # ``python scripts/calibrate_roi.py``
    from _common import REPO_ROOT, box_xyxy, configure_cli_encoding, iter_vehicle_plate_pairs, load_json, records_for_split, resolve_data_path, write_profile


LOGGER = logging.getLogger("calibrate_roi")
VEHICLE_CLASSES = ("motorcycle", "car", "van_pickup", "truck", "bus", "three_wheeler")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Hiệu chuẩn roi.per_class từ cặp xe-biển GT tập train (§3.2D).")
    parser.add_argument("--split", type=Path, required=True, help="Split JSON; chỉ đọc splits.train.")
    parser.add_argument("--device-id", type=str, default=None, help="Ghi profile configs/profiles/<device-id>.json.")
    parser.add_argument("--out", type=Path, default=None, help="Profile đích tùy chọn; cần nếu không có --device-id.")
    parser.add_argument("--config-dir", type=Path, default=REPO_ROOT / "configs")
    parser.add_argument("--jitter-samples", type=int, default=100, help="Số hộp jitter cho mỗi cặp GT.")
    parser.add_argument("--seed", type=int, default=0, help="Seed tái lập các jitter ±10%% tâm / ±15%% kích thước.")
    return parser


def _image_hw(record: dict[str, Any], split_path: Path) -> tuple[int, int]:
    frame_path = record.get("frame_path") or record.get("image_path") or record.get("image") or record.get("path")
    if isinstance(frame_path, str):
        image_path = resolve_data_path(frame_path, manifest_path=split_path)
        image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(f"Cannot read source frame: {image_path}")
        return tuple(int(v) for v in image.shape[:2])
    width = record.get("frame_width", record.get("image_width", record.get("width")))
    height = record.get("frame_height", record.get("image_height", record.get("height")))
    if width and height:
        return int(height), int(width)
    raise ValueError("Each train GT pair needs a readable frame_path/image_path or frame_width/frame_height.")


def _crop_bounds(box: np.ndarray, top_trim: float, pad: float, frame_hw: tuple[int, int]) -> tuple[float, float, float, float]:
    height, width = frame_hw
    x1, y1, x2, y2 = (float(v) for v in box)
    bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
    return (
        max(0.0, math.floor(x1 - pad * bw)),
        max(0.0, math.floor(y1 + top_trim * bh - pad * bh)),
        min(float(width), math.ceil(x2 + pad * bw)),
        min(float(height), math.ceil(y2 + pad * bh)),
    )


def _covered_area_fraction(vehicle_box: np.ndarray, plate_box: np.ndarray, top_trim: float,
                           pad: float, frame_hw: tuple[int, int]) -> float:
    rx1, ry1, rx2, ry2 = _crop_bounds(vehicle_box, top_trim, pad, frame_hw)
    px1, py1, px2, py2 = (float(v) for v in plate_box)
    intersection = max(0.0, min(rx2, px2) - max(rx1, px1)) * max(0.0, min(ry2, py2) - max(ry1, py1))
    plate_area = max(0.0, px2 - px1) * max(0.0, py2 - py1)
    return intersection / plate_area if plate_area > 0 else 0.0


def _jitter_vehicle_box(box: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    cx += rng.uniform(-0.10, 0.10) * width
    cy += rng.uniform(-0.10, 0.10) * height
    width *= rng.uniform(0.85, 1.15)
    height *= rng.uniform(0.85, 1.15)
    return np.asarray([cx - width / 2.0, cy - height / 2.0, cx + width / 2.0, cy + height / 2.0], dtype=np.float64)


def _pad_success_rate(rows: list[dict[str, Any]], trim: float, pad: float) -> float:
    pair_success: list[bool] = []
    for row in rows:
        fractions = [
            _covered_area_fraction(jitter, row["plate_box"], trim, pad, row["frame_hw"])
            for jitter in row["jittered_boxes"]
        ]
        pair_success.append(float(np.mean(np.asarray(fractions) >= 0.98)) >= 0.98)
    return float(np.mean(pair_success)) if pair_success else 0.0


def calibrate_pairs(pairs: list[dict[str, Any]], *, seed: int = 0, jitter_samples: int = 100) -> dict[str, dict[str, float]]:
    if jitter_samples < 1:
        raise ValueError("jitter_samples must be positive")
    if not pairs:
        raise ValueError("No train vehicle/plate GT pairs were found.")
    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pair in pairs:
        cls = str(pair["vehicle_class"])
        if cls not in VEHICLE_CLASSES:
            raise ValueError(f"Unknown vehicle_class in GT pair: {cls!r}")
        vehicle_box = np.asarray(pair["vehicle_box_xyxy"], dtype=np.float64)
        plate_box = np.asarray(pair["plate_box_xyxy"], dtype=np.float64)
        if vehicle_box.shape != (4,) or plate_box.shape != (4,):
            raise ValueError("vehicle_box_xyxy and plate_box_xyxy must each contain four values.")
        vehicle_h = vehicle_box[3] - vehicle_box[1]
        if vehicle_h <= 0 or plate_box[3] <= plate_box[1] or plate_box[2] <= plate_box[0]:
            raise ValueError("GT boxes must have positive area.")
        row = dict(pair)
        row["vehicle_box"] = vehicle_box
        row["plate_box"] = plate_box
        row["plate_top_rel"] = float(np.clip((plate_box[1] - vehicle_box[1]) / vehicle_h, 0.0, 1.0))
        row["jittered_boxes"] = []
        by_class[cls].append(row)

    rng = np.random.default_rng(seed)
    results: dict[str, dict[str, float]] = {}
    for cls, rows in sorted(by_class.items()):
        p2 = float(np.percentile([row["plate_top_rel"] for row in rows], 2.0))
        trim_unrounded = max(0.0, p2 - 0.05)
        trim = min(0.9, math.floor(trim_unrounded / 0.05 + 0.5) * 0.05)
        for row in rows:
            row["jittered_boxes"] = [
                _jitter_vehicle_box(row["vehicle_box"], rng) for _ in range(jitter_samples)
            ]

        low, high = 0.0, 0.5
        if _pad_success_rate(rows, trim, high) < 0.98:
            raise ValueError(
                f"Cannot reach 98% plate-area coverage in 98% pairs for {cls} with pad_ratio <= 0.5."
            )
        for _ in range(20):
            mid = (low + high) / 2.0
            if _pad_success_rate(rows, trim, mid) >= 0.98:
                high = mid
            else:
                low = mid
        pad_rounded_up = math.ceil(high * 10000.0) / 10000.0
        while pad_rounded_up <= 0.5 and _pad_success_rate(rows, trim, pad_rounded_up) < 0.98:
            pad_rounded_up += 0.0001
        if pad_rounded_up > 0.5:
            raise ValueError(f"Rounded pad_ratio cannot meet coverage target for {cls}.")
        results[cls] = {"top_trim_ratio": round(trim, 2), "pad_ratio": round(pad_rounded_up, 4)}
    return results


def load_train_pairs(split_path: Path) -> list[dict[str, Any]]:
    payload = load_json(split_path)
    pairs: list[dict[str, Any]] = []
    for record in records_for_split(payload, "train"):
        for pair in iter_vehicle_plate_pairs(record):
            pair["frame_hw"] = _image_hw(pair, split_path)
            pairs.append(pair)
    return pairs


def main() -> int:
    configure_cli_encoding()
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    LOGGER.info("seed=%d jitter_samples=%d train-only", args.seed, args.jitter_samples)
    try:
        if args.out is None and not args.device_id:
            raise ValueError("Specify --device-id or --out for the calibrated profile.")
        pairs = load_train_pairs(args.split)
        values = calibrate_pairs(pairs, seed=args.seed, jitter_samples=args.jitter_samples)
        target = args.out or args.config_dir / "profiles" / f"{args.device_id}.json"
        write_profile(target, {"roi": {"per_class": values}})
        for cls, result in values.items():
            LOGGER.info("%s: pairs=%d top_trim_ratio=%.2f pad_ratio=%.4f", cls,
                        sum(pair["vehicle_class"] == cls for pair in pairs),
                        result["top_trim_ratio"], result["pad_ratio"])
        LOGGER.info("Wrote calibrated ROI profile %s", target)
        return 0
    except (OSError, ValueError, TypeError) as exc:
        LOGGER.error("ROI calibration failed: %s", exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
