"""Generate OCR tensors using the exact serving preprocessor (§3.4B, §6.3)."""

from __future__ import annotations

import argparse
import hashlib
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    from ._common import REPO_ROOT, configure_cli_encoding, ensure_empty_or_new_dir, json_with_sha256, load_json, normalized_plate_text, record_path, records_for_split, resolve_data_path, sha256_bytes, write_json
except ImportError:  # ``python scripts/make_m3_dataset.py``
    from _common import REPO_ROOT, configure_cli_encoding, ensure_empty_or_new_dir, json_with_sha256, load_json, normalized_plate_text, record_path, records_for_split, resolve_data_path, sha256_bytes, write_json

from edge_alpr.config import load_config
from edge_alpr.plate.ocr_preprocess import ocr_preprocess


LOGGER = logging.getLogger("make_m3_dataset")
VALID_LAYOUTS = {"plate_1line", "plate_2line"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sinh crop OCR 48x224 bằng ocr_preprocess; augment ảnh thô chỉ ở train (§6.3).")
    parser.add_argument("--split", type=Path, required=True, help="Split JSON chứa crop/plate box và nhãn.")
    parser.add_argument("--config-dir", type=Path, default=REPO_ROOT / "configs")
    parser.add_argument("--out-dir", type=Path, required=True, help="Thư mục mới hoặc rỗng cho ảnh và manifest.")
    parser.add_argument("--augmentations-per-sample", type=int, default=1, help="Số biến thể raw tăng cường thêm mỗi mẫu train.")
    parser.add_argument("--seed", type=int, default=0, help="Seed tái lập các augmentation ảnh thô.")
    parser.add_argument("--allow-processed", action="store_true", help="Cho phép ghi vào data/processed (mặc định bị chặn).")
    return parser


def _crop_from_record(record: dict[str, Any], split_path: Path) -> np.ndarray:
    crop_ref = record_path(record, "plate_crop_path", "crop_path", "plate_image_path", "crop")
    if crop_ref:
        crop = cv2.imread(str(resolve_data_path(crop_ref, manifest_path=split_path)), cv2.IMREAD_COLOR)
        if crop is None:
            raise ValueError(f"Cannot read plate crop: {crop_ref}")
        return crop
    frame_ref = record_path(record, "frame_path", "frame", "source")
    box = record.get("plate_box_xyxy", record.get("plate_bbox_xyxy", record.get("plate_box")))
    if frame_ref is None and box is not None:
        frame_ref = record_path(record, "image_path", "image")
    if not frame_ref or not isinstance(box, (list, tuple)) or len(box) != 4:
        # M3 source indexes often directly point at a pre-cropped plate image.
        frame_ref = record_path(record, "image_path", "image")
        if frame_ref:
            crop = cv2.imread(str(resolve_data_path(frame_ref, manifest_path=split_path)), cv2.IMREAD_COLOR)
            if crop is not None:
                return crop
        raise ValueError("M3 record needs a plate crop path or frame_path + plate_box_xyxy.")
    frame = cv2.imread(str(resolve_data_path(frame_ref, manifest_path=split_path)), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"Cannot read source frame: {frame_ref}")
    x1, y1, x2, y2 = (int(round(float(v))) for v in box)
    height, width = frame.shape[:2]
    crop = frame[max(0, y1):min(height, y2), max(0, x1):min(width, x2)].copy()
    if crop.size == 0:
        raise ValueError(f"Plate box is empty after clipping in {frame_ref}.")
    return crop


def _motion_blur(image: np.ndarray, kernel_size: int, angle_deg: float) -> np.ndarray:
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    center = (kernel_size - 1) / 2.0
    radius = (kernel_size - 1) / 2.0
    angle = np.deg2rad(angle_deg)
    dx, dy = radius * np.cos(angle), radius * np.sin(angle)
    cv2.line(kernel, (int(round(center - dx)), int(round(center - dy))),
             (int(round(center + dx)), int(round(center + dy))), 1.0, thickness=1)
    total = float(kernel.sum())
    if total <= 0:
        kernel[kernel_size // 2, :] = 1.0
        total = float(kernel.sum())
    kernel /= total
    return cv2.filter2D(image, -1, kernel, borderType=cv2.BORDER_REPLICATE)


def augment_raw_crop(crop: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply blur, JPEG, noise, gamma and a mild perspective warp before unwrap."""
    image = np.asarray(crop, dtype=np.uint8).copy()
    if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        raise ValueError("Raw OCR crop must be a non-empty BGR image.")
    kernel_size = int(rng.integers(3, 10))
    image = _motion_blur(image, kernel_size, float(rng.uniform(0.0, 180.0)))
    quality = int(rng.integers(30, 91))
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if ok:
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if decoded is not None:
            image = decoded
    sigma = float(rng.uniform(1.0, 12.0))
    noise = rng.normal(0.0, sigma, image.shape).astype(np.float32)
    image = np.clip(image.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)
    gamma = float(rng.uniform(0.75, 1.35))
    lut = np.clip(np.power(np.arange(256, dtype=np.float32) / 255.0, gamma) * 255.0, 0, 255).astype(np.uint8)
    image = cv2.LUT(image, lut)

    height, width = image.shape[:2]
    corner = float(rng.uniform(0.0, 0.02))
    jitter = np.asarray([
        [rng.uniform(-corner, corner) * width, rng.uniform(-corner, corner) * height]
        for _ in range(4)
    ], dtype=np.float32)
    source = np.asarray([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    target = source + jitter
    transform = cv2.getPerspectiveTransform(source, target)
    return cv2.warpPerspective(image, transform, (width, height), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)


def _layout(record: dict[str, Any]) -> str:
    value = record.get("plate_layout", record.get("layout"))
    if value not in VALID_LAYOUTS:
        raise ValueError(f"M3 record plate_layout must be one of {sorted(VALID_LAYOUTS)}, got {value!r}.")
    return str(value)


def _label(record: dict[str, Any]) -> str:
    value = next((record.get(key) for key in ("clean", "plate_text", "text", "label") if record.get(key)), None)
    text = normalized_plate_text(value)
    if not text:
        raise ValueError("M3 record is missing a non-empty clean plate text label.")
    return text


def generate_dataset(split_payload: dict[str, Any], *, split_path: Path, config: dict[str, Any],
                     out_dir: Path, seed: int = 0, augmentations_per_sample: int = 1,
                     allow_processed: bool = False) -> dict[str, Any]:
    if augmentations_per_sample < 0:
        raise ValueError("augmentations_per_sample must be >= 0")
    out_dir = ensure_empty_or_new_dir(out_dir, allow_processed=allow_processed)
    shape = config.get("m3", {}).get("rec_image_shape", [3, 48, 224])
    if not isinstance(shape, (list, tuple)) or len(shape) != 3 or int(shape[1]) != 48 or int(shape[2]) != 224:
        raise ValueError(f"M3 rec_image_shape must be [3, 48, 224], got {shape!r}.")
    rec_hw = (int(shape[1]), int(shape[2]))
    split_band = tuple(float(v) for v in config.get("m3", {}).get("split_band", [0.40, 0.62]))
    overlap = int(config.get("m3", {}).get("split_overlap_px", 2))
    rng = np.random.default_rng(seed)
    manifest_samples: list[dict[str, Any]] = []
    text_lists: dict[str, list[str]] = {split: [] for split in ("train", "val", "test")}
    counts = {split: 0 for split in text_lists}

    for split in ("train", "val", "test"):
        rows = records_for_split(split_payload, split)
        for index, record in enumerate(rows):
            raw_crop = _crop_from_record(record, split_path)
            layout, text = _layout(record), _label(record)
            variants: list[tuple[str, np.ndarray]] = [("raw", raw_crop)]
            if split == "train":
                for augmentation_index in range(augmentations_per_sample):
                    variants.append((f"aug{augmentation_index:03d}", augment_raw_crop(raw_crop, rng)))
            for variant_name, variant in variants:
                # Augmentation, when selected, has already been applied to the
                # raw BGR crop above. This is the exact serve-time unwrap/resize.
                processed = ocr_preprocess(
                    variant,
                    layout,  # type: ignore[arg-type]
                    rec_image_hw=rec_hw,
                    split_band=split_band,
                    split_overlap_px=overlap,
                )
                stem_input = f"{split}|{index}|{record.get('id', '')}|{variant_name}|{record.get('plate_crop_path', record.get('frame_path', ''))}"
                stem = hashlib.sha1(stem_input.encode("utf-8")).hexdigest()[:16]
                image_dir = out_dir / "images" / split
                image_dir.mkdir(parents=True, exist_ok=True)
                image_name = f"ocr_{stem}.jpg"
                output_path = image_dir / image_name
                if output_path.exists():
                    raise FileExistsError(f"Generated sample already exists: {output_path}")
                ok, encoded = cv2.imencode(".jpg", processed, [cv2.IMWRITE_JPEG_QUALITY, 95])
                if not ok:
                    raise ValueError(f"Cannot encode generated OCR image for split={split}, row={index}.")
                image_bytes = encoded.tobytes()
                output_path.write_bytes(image_bytes)
                relative = output_path.relative_to(out_dir).as_posix()
                text_lists[split].append(f"{relative}\t{text}")
                manifest_samples.append({
                    "split": split,
                    "image": relative,
                    "text": text,
                    "plate_layout": layout,
                    "augmentation": variant_name,
                    "image_sha256": sha256_bytes(image_bytes),
                    "group_id": record.get("group_id", "default"),
                })
                counts[split] += 1

    if not manifest_samples:
        raise ValueError("No M3 crops were generated.")
    for split, rows in text_lists.items():
        (out_dir / f"{split}_ctc_48x224.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    manifest = json_with_sha256({
        "schema_version": 3,
        "module": "m3_ocr",
        "seed": int(seed),
        "source_split_sha256": split_payload.get("sha256"),
        "rec_image_shape": [3, rec_hw[0], rec_hw[1]],
        "samples": manifest_samples,
    })
    write_json(out_dir / "manifest.json", manifest, refuse_existing=True)
    return {"manifest": manifest, "counts": counts, "out_dir": out_dir}


def main() -> int:
    configure_cli_encoding()
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    LOGGER.info("seed=%d augmentations_per_train_sample=%d", args.seed, args.augmentations_per_sample)
    try:
        split_payload = load_json(args.split)
        config = load_config(args.config_dir).inference
        result = generate_dataset(
            split_payload,
            split_path=args.split,
            config=config,
            out_dir=args.out_dir,
            seed=args.seed,
            augmentations_per_sample=args.augmentations_per_sample,
            allow_processed=args.allow_processed,
        )
        LOGGER.info("Generated M3 samples train=%d val=%d test=%d at %s; manifest_sha256=%s",
                    *(result["counts"][split] for split in ("train", "val", "test")),
                    result["out_dir"], result["manifest"]["sha256"])
        return 0
    except (OSError, ValueError, TypeError, KeyError) as exc:
        LOGGER.error("M3 dataset generation failed: %s", exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
