"""Calibrate sharpness P20 from correctly read validation crops (§3.4E)."""

from __future__ import annotations

import argparse
import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    from ._common import REPO_ROOT, box_xyxy, configure_cli_encoding, load_json, metadata_value, normalized_plate_text, record_path, records_for_split, resolve_data_path, write_profile
except ImportError:  # ``python scripts/calibrate_sharpness.py``
    from _common import REPO_ROOT, box_xyxy, configure_cli_encoding, load_json, metadata_value, normalized_plate_text, record_path, records_for_split, resolve_data_path, write_profile

from edge_alpr.detect.plate import compute_plate_sharpness


LOGGER = logging.getLogger("calibrate_sharpness")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Đặt min_sharpness=P20 từ crop đọc đúng ở val, tách thiết bị/ngày-đêm (§3.4E).")
    parser.add_argument("--split", type=Path, required=True, help="Split JSON; chỉ đọc splits.val.")
    parser.add_argument("--device-id", type=str, default=None, help="Chỉ hiệu chuẩn thiết bị này; thiếu metadata dùng ID này.")
    parser.add_argument("--config-dir", type=Path, default=REPO_ROOT / "configs")
    parser.add_argument("--out-dir", type=Path, default=None, help="Thư mục profiles; mặc định <config-dir>/profiles.")
    parser.add_argument("--seed", type=int, default=0, help="Seed ghi log; percentile không lấy mẫu ngẫu nhiên.")
    return parser


def _is_correct(record: dict[str, Any]) -> bool:
    for key in ("read_correct", "ocr_correct", "correct"):
        if key in record:
            value = record[key]
            if isinstance(value, str):
                return value.strip().lower() in {"1", "true", "yes", "correct"}
            return bool(value)
    expected = next((record.get(key) for key in ("clean", "plate_text", "gt_text", "label") if record.get(key)), None)
    predicted = next((record.get(key) for key in ("predicted_text", "ocr_text", "prediction") if record.get(key)), None)
    if expected is None or predicted is None:
        return False
    return normalized_plate_text(expected) == normalized_plate_text(predicted)


def _load_crop(record: dict[str, Any], split_path: Path) -> np.ndarray | None:
    crop_ref = record_path(record, "plate_crop_path", "crop_path", "plate_image_path")
    if crop_ref:
        crop = cv2.imread(str(resolve_data_path(crop_ref, manifest_path=split_path)), cv2.IMREAD_COLOR)
        return crop
    frame_ref = record_path(record, "frame_path", "image_path", "image", "frame", "path")
    box = box_xyxy(record, "plate_box_xyxy", "plate_bbox_xyxy", "plate_box", "plate_bbox")
    if not frame_ref or box is None:
        return None
    frame = cv2.imread(str(resolve_data_path(frame_ref, manifest_path=split_path)), cv2.IMREAD_COLOR)
    if frame is None:
        return None
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    height, width = frame.shape[:2]
    return frame[max(0, y1):min(height, y2), max(0, x1):min(width, x2)].copy()


def _daynight(record: dict[str, Any]) -> str:
    value = metadata_value(record, ("day_night", "daynight", "time_of_day", "lighting"))
    if value in {"daytime", "sunny", "true", "1"}:
        return "day"
    if value in {"nighttime", "dark", "false", "0"}:
        return "night"
    return value


def collect_sharpness(split_path: Path, *, device_id: str | None = None) -> dict[tuple[str, str], list[float]]:
    payload = load_json(split_path)
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for index, record in enumerate(records_for_split(payload, "val")):
        if not _is_correct(record):
            continue
        record_device = record.get("device_id")
        if record_device is None and isinstance(record.get("metadata"), dict):
            record_device = record["metadata"].get("device_id")
        target_device = str(record_device) if record_device not in (None, "") else (device_id or "default")
        if device_id and record_device not in (None, "") and str(record_device) != device_id:
            continue
        crop = _load_crop(record, split_path)
        if crop is None or crop.size == 0:
            LOGGER.warning("Skipping correct val row #%d without a readable crop", index)
            continue
        sharpness = compute_plate_sharpness(crop, target_height=48, min_height=8, min_width=16)
        if sharpness is None or not np.isfinite(sharpness):
            LOGGER.warning("Skipping val row #%d below the sharpness crop size floor", index)
            continue
        grouped[(target_device, _daynight(record))].append(float(sharpness))
    return dict(grouped)


def profile_file_stem(device_id: str, daynight: str) -> str:
    safe_device = re.sub(r"[^A-Za-z0-9_.-]+", "_", device_id).strip("._") or "default"
    safe_condition = re.sub(r"[^A-Za-z0-9_.-]+", "_", daynight).strip("._") or "default"
    return safe_device if safe_condition == "default" else f"{safe_device}_{safe_condition}"


def main() -> int:
    configure_cli_encoding()
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    LOGGER.info("seed=%d source split=val", args.seed)
    try:
        grouped = collect_sharpness(args.split, device_id=args.device_id)
        if not grouped:
            raise ValueError("No correctly read validation crops with measurable sharpness were found.")
        out_dir = args.out_dir or args.config_dir / "profiles"
        for (device, condition), values in sorted(grouped.items()):
            threshold = float(np.percentile(np.asarray(values, dtype=np.float64), 20.0))
            target = out_dir / f"{profile_file_stem(device, condition)}.json"
            write_profile(target, {"ocr_voting": {"min_sharpness": threshold}})
            LOGGER.info(
                "device_id=%s day_night=%s correct_crops=%d P20=%.6f profile=%s",
                device, condition, len(values), threshold, target,
            )
        return 0
    except (OSError, ValueError, TypeError) as exc:
        LOGGER.error("Sharpness calibration failed: %s", exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
