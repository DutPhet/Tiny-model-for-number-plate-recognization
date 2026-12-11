"""Cross-module image and plate-text leakage audit (§6.5)."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]


def configure_cli_encoding() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


def load_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8-sig") as stream:
            return json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read JSON file {path}: {exc}") from exc


def normalized_plate_text(value: Any) -> str:
    return "".join(char for char in str(value or "").upper() if char.isalnum())


def record_path(record: Mapping[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def records_for_split(payload: Any, split_name: str) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [dict(row) for row in payload if isinstance(row, Mapping)]
    if not isinstance(payload, Mapping):
        raise ValueError("Split file must be a JSON object or list.")
    split_map = payload.get("splits")
    rows = split_map.get(split_name, []) if isinstance(split_map, Mapping) else payload.get(split_name, [])
    if not isinstance(rows, list):
        raise ValueError(f"Split '{split_name}' must contain a list of records.")
    return [dict(row) for row in rows if isinstance(row, Mapping)]


def resolve_data_path(
    value: str | Path, *, manifest_path: Path | None = None, base_dir: Path | None = None,
) -> Path:
    candidate = Path(value).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    bases = [base_dir] if base_dir is not None else []
    if manifest_path is not None:
        bases.extend((manifest_path.resolve().parent, REPO_ROOT))
    else:
        bases.append(REPO_ROOT)
    for base in bases:
        resolved = (base.resolve() / candidate).resolve()
        if resolved.exists():
            return resolved
    return ((bases[0].resolve() if bases else REPO_ROOT) / candidate).resolve()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


LOGGER = logging.getLogger("check_leakage")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VALID_SPLITS = {"train", "val", "test"}


@dataclass(frozen=True)
class ImageSample:
    path: Path
    split: str
    module: str
    dhash: int | None = None


@dataclass
class _BkNode:
    value: int
    samples: list[ImageSample]
    children: dict[int, "_BkNode"]


class _BkTree:
    def __init__(self) -> None:
        self.root: _BkNode | None = None

    @staticmethod
    def _distance(left: int, right: int) -> int:
        return (left ^ right).bit_count()

    def add(self, value: int, sample: ImageSample) -> None:
        if self.root is None:
            self.root = _BkNode(value, [sample], {})
            return
        node = self.root
        while True:
            distance = self._distance(value, node.value)
            if distance == 0:
                node.samples.append(sample)
                return
            child = node.children.get(distance)
            if child is None:
                node.children[distance] = _BkNode(value, [sample], {})
                return
            node = child

    def query(self, value: int, radius: int) -> list[tuple[int, ImageSample]]:
        matches: list[tuple[int, ImageSample]] = []
        if self.root is None:
            return matches
        pending = [self.root]
        while pending:
            node = pending.pop()
            distance = self._distance(value, node.value)
            if distance <= radius:
                matches.extend((distance, sample) for sample in node.samples)
            low, high = distance - radius, distance + radius
            pending.extend(child for edge, child in node.children.items() if low <= edge <= high)
        return matches


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Quét SHA-256, pHash/dHash và chuỗi biển qua 3 module (§6.5).")
    parser.add_argument("--split", type=Path, default=None, help="Split JSON tùy chọn; đọc thêm các mẫu trong split manifest.")
    parser.add_argument("--module1-dir", type=Path, default=REPO_ROOT / "data/processed/module1_vehicle_det")
    parser.add_argument("--module2-dir", type=Path, default=REPO_ROOT / "data/processed/module2_plate_det")
    parser.add_argument("--module3-dir", type=Path, default=REPO_ROOT / "data/processed/module3_ocr")
    parser.add_argument("--max-hamming", type=int, default=6, help="Ngưỡng Hamming cho từng perceptual hash (mặc định 6).")
    parser.add_argument("--seed", type=int, default=0, help="Được ghi log để truy vết lần kiểm tra; phép quét là xác định.")
    return parser


def _split_from_path(path: Path) -> str | None:
    for part in path.parts:
        lower = part.lower()
        if lower in VALID_SPLITS:
            return lower
    match = re.match(r"^(train|val|test)(?:_|\.)", path.name.lower())
    return match.group(1) if match else None


def collect_yolo_images(module_dir: Path, module_name: str) -> list[ImageSample]:
    samples: list[ImageSample] = []
    for split in sorted(VALID_SPLITS):
        candidates = (
            module_dir / "images" / split,
            module_dir / split / "images",
            module_dir / split,
        )
        for search_dir in candidates:
            if not search_dir.is_dir():
                continue
            paths = [
                path for path in sorted(search_dir.rglob("*"))
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            ]
            if not paths:
                continue
            samples.extend(ImageSample(path.resolve(), split, module_name) for path in paths)
            break
    return samples


def _parse_ocr_index(index_path: Path, module_dir: Path, split: str) -> tuple[list[ImageSample], list[tuple[str, str, str, str]]]:
    images: list[ImageSample] = []
    plates: list[tuple[str, str, str, str]] = []
    with index_path.open("r", encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split("\t", 1)
            if len(parts) != 2:
                parts = stripped.rsplit(maxsplit=1)
            if len(parts) != 2:
                LOGGER.warning("Skipping malformed OCR index row %s:%d", index_path, line_no)
                continue
            image_ref, text = parts
            image_path = resolve_data_path(image_ref, base_dir=module_dir)
            if image_path.is_file():
                images.append(ImageSample(image_path, split, "module3_ocr"))
            clean = normalized_plate_text(text)
            if clean:
                plates.append((clean, split, "module3_ocr", f"{index_path}:{line_no}"))
    return images, plates


def _phashes(image_path: Path) -> tuple[int, int]:
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None or image.size == 0:
        raise ValueError(f"Cannot decode image: {image_path}")
    dhash_image = cv2.resize(image, (9, 8), interpolation=cv2.INTER_AREA)
    dhash = 0
    for row in range(8):
        bits = dhash_image[row, 1:] > dhash_image[row, :-1]
        for bit in bits:
            dhash = (dhash << 1) | int(bit)

    phash_image = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(phash_image)
    low = dct[:8, :8]
    median = float(np.median(low.reshape(-1)[1:]))
    bits = low >= median
    phash = 0
    for bit in bits.reshape(-1):
        phash = (phash << 1) | int(bit)
    return dhash, phash


def _collect_manifest_samples(split_path: Path) -> tuple[list[ImageSample], list[tuple[str, str, str, str]]]:
    payload = load_json(split_path)
    images: list[ImageSample] = []
    plates: list[tuple[str, str, str, str]] = []
    for split in sorted(VALID_SPLITS):
        for index, record in enumerate(records_for_split(payload, split)):
            image_ref = record_path(record, "plate_crop_path", "crop_path", "image_path", "image", "frame_path", "path")
            if image_ref:
                path = resolve_data_path(image_ref, manifest_path=split_path)
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                    images.append(ImageSample(path, split, str(record.get("module", "split_manifest"))))
            value = next((record.get(key) for key in ("clean", "plate_text", "text", "label") if record.get(key)), None)
            clean = normalized_plate_text(value)
            if clean:
                module = str(record.get("module", "split_manifest"))
                plates.append((clean, split, module, f"{split_path}#{index}"))
    return images, plates


def scan_leakage(
    module_dirs: dict[str, Path],
    *,
    max_hamming: int = 6,
    split_path: Path | None = None,
) -> list[str]:
    if not 0 <= max_hamming <= 6:
        raise ValueError("max_hamming must be between 0 and 6 (§6.5).")
    image_samples: list[ImageSample] = []
    plate_rows: list[tuple[str, str, str, str]] = []
    for module_name in ("module1_vehicle_det", "module2_plate_det"):
        image_samples.extend(collect_yolo_images(module_dirs[module_name], module_name))

    module3 = module_dirs["module3_ocr"]
    if module3.exists():
        for index_path in sorted(module3.glob("*_ctc_48x224.txt")):
            split = _split_from_path(index_path)
            if split is None:
                continue
            found_images, found_plates = _parse_ocr_index(index_path, module3, split)
            image_samples.extend(found_images)
            plate_rows.extend(found_plates)

    if split_path is not None:
        found_images, found_plates = _collect_manifest_samples(split_path)
        image_samples.extend(found_images)
        plate_rows.extend(found_plates)

    if not image_samples and not plate_rows:
        raise ValueError("No samples found in the three module directories or the split manifest.")

    findings: list[str] = []
    exact_seen: dict[str, list[ImageSample]] = defaultdict(list)
    p_tree = _BkTree()
    for sample in image_samples:
        digest = sha256_file(sample.path)
        for previous in exact_seen[digest]:
            if previous.split != sample.split:
                findings.append(
                    f"SHA-256 duplicate across {previous.split}/{sample.split} "
                    f"[{previous.module}/{sample.module}]: {previous.path} <> {sample.path}"
                )
        exact_seen[digest].append(sample)

        dhash, phash = _phashes(sample.path)
        # pHash narrows the search; the paired dHash check rejects matches that
        # arise from mostly-flat padding around small crops such as 48x224 OCR input.
        for phash_distance, previous in p_tree.query(phash, max_hamming):
            if previous.split == sample.split or previous.dhash is None:
                continue
            dhash_distance = (previous.dhash ^ dhash).bit_count()
            if dhash_distance <= max_hamming:
                findings.append(
                    f"perceptual hash Hamming(dHash={dhash_distance}, pHash={phash_distance}) "
                    f"across {previous.split}/{sample.split} [{previous.module}/{sample.module}]: "
                    f"{previous.path} <> {sample.path}"
                )
        p_tree.add(phash, ImageSample(sample.path, sample.split, sample.module, dhash))

    texts_by_split: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for text, split, module, source in plate_rows:
        texts_by_split[text][split].append(f"{module}:{source}")
    for text, by_split in sorted(texts_by_split.items()):
        for left, right in combinations(sorted(by_split), 2):
            findings.append(
                f"plate text leakage {text}: {left}={by_split[left][0]} {right}={by_split[right][0]}"
            )
    return findings


def main() -> int:
    configure_cli_encoding()
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    LOGGER.info("seed=%d max_hamming=%d (read-only scan)", args.seed, args.max_hamming)
    dirs = {
        "module1_vehicle_det": args.module1_dir,
        "module2_plate_det": args.module2_dir,
        "module3_ocr": args.module3_dir,
    }
    try:
        findings = scan_leakage(dirs, max_hamming=args.max_hamming, split_path=args.split)
    except (OSError, ValueError) as exc:
        LOGGER.error("Leakage scan failed: %s", exc)
        return 2
    if findings:
        LOGGER.error("Found %d possible leakage pairs/groups:", len(findings))
        for finding in findings[:100]:
            LOGGER.error("%s", finding)
        if len(findings) > 100:
            LOGGER.error("Additional findings omitted: %d", len(findings) - 100)
        return 1
    LOGGER.info("No cross-split image or plate-text leakage found among %d directories.", len(dirs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
