"""Lightweight dataset validators and manifest preparation for M1–M4."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys
import math
from typing import Any, Sequence

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from edge_alpr.plate.rules import normalize_plate_text, validate_vn_plate
from edge_alpr.types import PLATE_CHARSET, PLATE_LAYOUTS, VEHICLE_CLASSES


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
YOLO_CLASSES: dict[str, tuple[str, ...]] = {
    "m1": VEHICLE_CLASSES,
    "m2": PLATE_LAYOUTS,
    "m4": ("face",),
}
YOLO_INPUT_HW: dict[str, tuple[int, int]] = {
    "m1": (384, 640),
    "m2": (384, 384),
    "m4": (384, 640),
}
YOLO_IMAGE_SCOPE: dict[str, str] = {
    "m1": "full_frame",
    "m2": "vehicle_roi",
    "m4": "full_frame",
}


def _resolve(path: str | Path) -> Path:
    value = Path(path).expanduser()
    return value.resolve() if value.is_absolute() else (ROOT / value).resolve()


def check_yolo_dataset(root: str | Path, task: str) -> dict[str, Any]:
    """Validate YOLO detect directory layout and normalized label rows."""
    if task not in YOLO_CLASSES:
        raise ValueError("task phải là m1, m2 hoặc m4")
    dataset = _resolve(root)
    class_names = YOLO_CLASSES[task]
    class_counts: Counter[int] = Counter()
    errors: list[str] = []
    images_seen = 0
    objects_seen = 0
    for split in ("train", "val"):
        image_dir = dataset / "images" / split
        label_dir = dataset / "labels" / split
        if not image_dir.is_dir():
            errors.append(f"Thiếu thư mục {image_dir}")
        if not label_dir.is_dir():
            errors.append(f"Thiếu thư mục {label_dir}")
        if not image_dir.is_dir() or not label_dir.is_dir():
            continue
        images = sorted(path for path in image_dir.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
        labels = sorted(label_dir.rglob("*.txt"))
        images_seen += len(images)
        image_relative = {image.relative_to(image_dir).with_suffix("") for image in images}
        for label_file in labels:
            relative = label_file.relative_to(label_dir).with_suffix("")
            if relative not in image_relative:
                errors.append(f"Nhãn không có ảnh tương ứng: {label_file}")
            try:
                rows = label_file.read_text(encoding="utf-8-sig").splitlines()
            except OSError as exc:
                errors.append(f"Không đọc được {label_file}: {exc}")
                continue
            for line_number, line in enumerate(rows, start=1):
                fields = line.split()
                if not fields:
                    continue
                location = f"{label_file}:{line_number}"
                if len(fields) != 5:
                    errors.append(f"{location}: mỗi detection cần đúng 5 cột class_id x y w h")
                    continue
                try:
                    raw_class = float(fields[0])
                    values = [float(value) for value in fields[1:]]
                except ValueError:
                    errors.append(f"{location}: nhãn chứa giá trị không phải số")
                    continue
                if not math.isfinite(raw_class) or not raw_class.is_integer():
                    errors.append(f"{location}: class_id phải là số nguyên hữu hạn")
                    continue
                class_id = int(raw_class)
                if not 0 <= class_id < len(class_names):
                    errors.append(f"{location}: class_id={fields[0]} ngoài [0, {len(class_names) - 1}]")
                    continue
                if any(not (value == value and abs(value) != float("inf") and 0.0 <= value <= 1.0) for value in values):
                    errors.append(f"{location}: tọa độ/size phải hữu hạn và thuộc [0, 1]")
                    continue
                if values[2] <= 0.0 or values[3] <= 0.0:
                    errors.append(f"{location}: chiều rộng và chiều cao box phải lớn hơn 0")
                    continue
                class_counts[class_id] += 1
                objects_seen += 1
    return {
        "root": str(dataset),
        "task": task,
        "class_names": list(class_names),
        "input_hw": list(YOLO_INPUT_HW[task]),
        "image_scope": YOLO_IMAGE_SCOPE[task],
        "class_counts": {name: int(class_counts[index]) for index, name in enumerate(class_names)},
        "images": images_seen,
        "objects": objects_seen,
        "errors": errors,
        "ok": not errors,
    }


def _load_rules(path: str | Path) -> dict[str, Any]:
    rules_path = _resolve(path)
    with rules_path.open("r", encoding="utf-8-sig") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Luật biển số không phải YAML mapping: {rules_path}")
    return value


def _split_by_group(rows: list[dict[str, str]], val_ratio: float, seed: int) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError("val_ratio phải thuộc [0, 1)")
    if len(rows) < 2 or val_ratio == 0.0:
        return list(rows), []
    groups: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        relative = Path(row["image"])
        # A first-level directory commonly corresponds to a source video.
        # Flat manifests fall back to per-image groups because no video ID exists.
        group = row.get("video_id") or (relative.parts[0] if len(relative.parts) > 1 else relative.stem)
        groups.setdefault(group, []).append(row)
    if len(groups) == 1:
        # Never leak frames from one known source video across train/val.
        return list(rows), []
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    target = max(1, min(len(rows) - 1, round(len(rows) * val_ratio)))
    val_rows: list[dict[str, str]] = []
    # Keep the final complete group in train, even when the requested val
    # ratio would otherwise consume every sample.
    for key in keys[:-1]:
        if len(val_rows) >= target:
            break
        val_rows.extend(groups[key])
    val_ids = {id(row) for row in val_rows}
    train_rows = [row for row in rows if id(row) not in val_ids]
    return train_rows, val_rows


def _split_by_video_id(
    rows: list[dict[str, str]],
    *,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> dict[str, list[dict[str, str]]]:
    """Assign complete video groups to train/val/test while approximating sample ratios."""
    if any(not math.isfinite(value) or value < 0.0 for value in ratios) or not math.isclose(sum(ratios), 1.0, abs_tol=1e-8):
        raise ValueError("train/val/test ratios must be non-negative and sum to 1")
    groups: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        video_id = str(row.get("video_id", "")).strip()
        if not video_id:
            raise ValueError(f"Thiếu video_id cho mẫu {row.get('image', '')!r}")
        groups.setdefault(video_id, []).append(row)
    if len(groups) < 3:
        raise ValueError("Chia train/val/test theo video_id cần ít nhất 3 video_id khác nhau")

    names = ("train", "val", "test")
    active = [index for index, ratio in enumerate(ratios) if ratio > 0.0]
    if len(groups) < len(active):
        raise ValueError("Cần ít nhất một video_id cho mỗi split có tỷ lệ lớn hơn 0")
    targets = [len(rows) * ratio for ratio in ratios]
    counts = [0, 0, 0]
    result: dict[str, list[dict[str, str]]] = {name: [] for name in names}
    rng = random.Random(seed)
    tie_order = list(groups)
    rng.shuffle(tie_order)
    rank = {video_id: index for index, video_id in enumerate(tie_order)}
    ordered = sorted(groups, key=lambda video_id: (-len(groups[video_id]), rank[video_id]))

    for group_index, video_id in enumerate(ordered):
        remaining_groups = len(ordered) - group_index
        empty = [index for index in active if not result[names[index]]]
        eligible = empty if remaining_groups == len(empty) else active
        group_size = len(groups[video_id])

        def cost(split_index: int) -> tuple[float, int]:
            projected = list(counts)
            projected[split_index] += group_size
            score = sum(((projected[index] - targets[index]) / max(targets[index], 1.0)) ** 2 for index in range(3))
            return score, split_index

        selected = min(eligible, key=cost)
        result[names[selected]].extend(groups[video_id])
        counts[selected] += group_size
    return result


def _normalize_manifest_image(value: str, image_root: Path | None) -> str:
    path = Path(value).expanduser()
    if path.is_absolute() and image_root is not None:
        try:
            return path.resolve().relative_to(image_root.resolve()).as_posix()
        except ValueError:
            return path.resolve().as_posix()
    return path.as_posix()


def _load_video_id_manifest(path: str | Path | None, image_root: Path | None = None) -> dict[str, str]:
    if path is None:
        return {}
    source = _resolve(path)
    if not source.is_file():
        raise FileNotFoundError(f"Không tìm thấy manifest video_id: {source}")
    result: dict[str, str] = {}
    for line_no, line in enumerate(source.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split("\t")
        if len(fields) != 2 or not fields[0].strip() or not fields[1].strip():
            raise ValueError(f"{source}:{line_no}: cần image_path<TAB>video_id")
        result[_normalize_manifest_image(fields[0].strip(), image_root)] = fields[1].strip()
    return result


def _infer_video_id(image_ref: str) -> str | None:
    path = Path(image_ref)
    if path.is_absolute():
        parent = path.parent.name
        return parent if parent and parent.lower() not in {"images", "all", "train", "val", "test"} else None
    parts = path.parts
    if len(parts) >= 2:
        return str(parts[0])
    return None


def _write_yolo_data_yaml(path: Path, dataset_root: Path, task: str, split_paths: dict[str, Path]) -> None:
    names = YOLO_CLASSES[task]
    value: dict[str, Any] = {
        "path": dataset_root.as_posix(),
        "train": split_paths["train"].resolve().as_posix() if split_paths["train"].suffix == ".txt" else split_paths["train"].as_posix(),
        "val": split_paths["val"].resolve().as_posix() if split_paths["val"].suffix == ".txt" else split_paths["val"].as_posix(),
        "nc": len(names),
        "names": list(names),
    }
    if "test" in split_paths:
        value["test"] = split_paths["test"].resolve().as_posix() if split_paths["test"].suffix == ".txt" else split_paths["test"].as_posix()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(value, sort_keys=False, allow_unicode=True), encoding="utf-8")


def prepare_yolo_dataset(
    root: str | Path,
    task: str = "m1",
    *,
    output: str | Path | None = None,
    video_id_manifest: str | Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Write a YOLO data.yaml; split an unsplit images/all tree by video_id when present."""
    if task not in YOLO_CLASSES:
        raise ValueError("task phải là m1, m2 hoặc m4")
    dataset_root = _resolve(root)
    yaml_path = _resolve(output) if output is not None else dataset_root / "data.yaml"
    raw_image_dir = dataset_root / "images" / "all"
    raw_label_dir = dataset_root / "labels" / "all"
    mapping = _load_video_id_manifest(video_id_manifest, raw_image_dir if raw_image_dir.is_dir() else dataset_root / "images")

    if raw_image_dir.is_dir() and raw_label_dir.is_dir():
        records: list[dict[str, str]] = []
        for image_path in sorted(raw_image_dir.rglob("*")):
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            relative = image_path.relative_to(raw_image_dir)
            absolute_ref = (dataset_root / "images" / "all" / relative).resolve().as_posix()
            root_relative_ref = (Path("images") / "all" / relative).as_posix()
            video_id = (
                mapping.get(relative.as_posix())
                or mapping.get(root_relative_ref)
                or mapping.get(absolute_ref)
                or _infer_video_id(relative.as_posix())
            )
            if not video_id:
                raise ValueError(f"Không suy ra được video_id cho ảnh phẳng {image_path}; truyền --video-id-manifest")
            label_path = raw_label_dir / relative.with_suffix(".txt")
            if label_path.is_file():
                label_report = _read_yolo_label_rows(label_path, task)
                if label_report:
                    raise ValueError("\n".join(label_report))
            records.append({"image": absolute_ref, "label": label_path.as_posix(), "video_id": video_id})
        if not records:
            raise ValueError(f"Không có ảnh trong {raw_image_dir}")
        splits = _split_by_video_id(records, seed=seed)
        list_dir = dataset_root / "splits" / task
        list_dir.mkdir(parents=True, exist_ok=True)
        split_paths: dict[str, Path] = {}
        split_report: dict[str, Any] = {}
        for split, split_rows in splits.items():
            list_path = list_dir / f"{split}.txt"
            list_path.write_text("".join(f"{row['image']}\n" for row in split_rows), encoding="utf-8")
            split_paths[split] = list_path
            split_report[split] = {
                "images": len(split_rows),
                "video_ids": sorted({row["video_id"] for row in split_rows}),
            }
        (list_dir / "video_splits.json").write_text(json.dumps(split_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        split_paths = {}
        for split in ("train", "val", "test"):
            image_dir = dataset_root / "images" / split
            label_dir = dataset_root / "labels" / split
            if image_dir.is_dir() and label_dir.is_dir():
                split_paths[split] = image_dir
        if not {"train", "val"}.issubset(split_paths):
            raise FileNotFoundError(
                f"Cần images/train + images/val, hoặc images/all và labels/all dưới {dataset_root}"
            )
        report = check_yolo_dataset(dataset_root, task)
        if not report["ok"]:
            raise ValueError("\n".join(report["errors"]))
        if "test" in split_paths:
            test_labels = dataset_root / "labels" / "test"
            for label_path in sorted(test_labels.rglob("*.txt")):
                errors = _read_yolo_label_rows(label_path, task)
                if errors:
                    raise ValueError("\n".join(errors))
        split_report = {key: {"images": None, "video_ids": []} for key in split_paths}

    _write_yolo_data_yaml(yaml_path, dataset_root, task, split_paths)
    return {"root": str(dataset_root), "data_yaml": str(yaml_path), "task": task,
            "class_names": list(YOLO_CLASSES[task]), "splits": split_report}


def _read_yolo_label_rows(path: Path, task: str) -> list[str]:
    errors: list[str] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        location = f"{path}:{line_number}"
        if len(fields) != 5:
            errors.append(f"{location}: mỗi detection cần đúng 5 cột class_id x y w h")
            continue
        try:
            raw_class, values = float(fields[0]), [float(value) for value in fields[1:]]
        except ValueError:
            errors.append(f"{location}: nhãn chứa giá trị không phải số")
            continue
        if not math.isfinite(raw_class) or not raw_class.is_integer() or not 0 <= int(raw_class) < len(YOLO_CLASSES[task]):
            errors.append(f"{location}: class_id ngoài [0, {len(YOLO_CLASSES[task]) - 1}]")
        if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in values):
            errors.append(f"{location}: tọa độ/size phải hữu hạn và thuộc [0, 1]")
        elif values[2] <= 0.0 or values[3] <= 0.0:
            errors.append(f"{location}: chiều rộng và chiều cao box phải lớn hơn 0")
    return errors


def prepare_ocr_dataset(
    labels_path: str | Path,
    output_dir: str | Path,
    *,
    rules_path: str | Path = ROOT / "configs" / "plate_rules.yaml",
    images_dir: str | Path | None = None,
    val_ratio: float = 0.15,
    test_ratio: float | None = None,
    video_id_manifest: str | Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Normalize M3 labels and write shared 2/3-column train/val/test manifests."""
    source = _resolve(labels_path)
    if not source.is_file():
        raise FileNotFoundError(f"Không tìm thấy nhãn OCR: {source}")
    rules = _load_rules(rules_path)
    image_root = _resolve(images_dir) if images_dir is not None else None
    video_ids = _load_video_id_manifest(video_id_manifest, image_root or source.parent)
    rows: list[dict[str, str]] = []
    rejected: list[tuple[int, str, str]] = []
    charset = set(PLATE_CHARSET)
    for line_no, line in enumerate(source.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) not in (2, 3, 4):
            rejected.append((line_no, "", "expected image_path<TAB>PLATE_TEXT[<TAB>layout[<TAB>video_id]]"))
            continue
        image_ref, raw_text = parts[0].strip(), parts[1].strip()
        layout = "plate_1line"
        video_id = ""
        if len(parts) == 3:
            third = parts[2].strip()
            if third in {"plate_1line", "plate_2line"}:
                layout = third
            else:
                # Also accept image<TAB>label<TAB>video_id for early manifests.
                video_id = third
        elif len(parts) == 4:
            if parts[2].strip() not in {"plate_1line", "plate_2line"} or not parts[3].strip():
                rejected.append((line_no, image_ref, "4-column rows must be image<TAB>label<TAB>layout<TAB>video_id"))
                continue
            layout, video_id = parts[2].strip(), parts[3].strip()
        clean = normalize_plate_text(raw_text)
        validation = validate_vn_plate(clean, rules)
        invalid_chars = sorted(set(clean) - charset)
        if invalid_chars:
            rejected.append((line_no, image_ref, f"unsupported characters: {''.join(invalid_chars)}"))
            continue
        if not clean or not validation.valid:
            reason = getattr(validation, "rejected_reason", None) or "invalid Vietnamese plate format"
            rejected.append((line_no, image_ref, str(reason)))
            continue
        if image_root is not None:
            image_path = Path(image_ref).expanduser()
            image_path = image_path.resolve() if image_path.is_absolute() else (image_root / image_path).resolve()
            if not image_path.is_file():
                rejected.append((line_no, image_ref, "image file not found"))
                continue
            try:
                image_ref = image_path.relative_to(image_root).as_posix()
            except ValueError:
                image_ref = str(image_path)
        video_id = video_id or video_ids.get(_normalize_manifest_image(image_ref, image_root)) or video_ids.get(image_ref) or _infer_video_id(image_ref) or ""
        rows.append({"image": image_ref, "text": clean, "layout": layout, "video_id": video_id})

    if test_ratio is None:
        train_rows, val_rows = _split_by_group(rows, val_ratio, seed)
        splits = {"train": train_rows, "val": val_rows}
    else:
        if not 0.0 <= val_ratio < 1.0 or not 0.0 <= test_ratio < 1.0 or val_ratio + test_ratio >= 1.0:
            raise ValueError("val_ratio và test_ratio phải không âm và có tổng nhỏ hơn 1")
        ratios = (1.0 - val_ratio - test_ratio, val_ratio, test_ratio)
        splits = _split_by_video_id(rows, ratios=ratios, seed=seed)
    output = _resolve(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for split, split_rows in splits.items():
        # PP-OCR's SimpleDataSet consumes exactly image_path<TAB>label.
        (output / f"{split}.txt").write_text(
            "".join(f"{row['image']}\t{row['text']}\n" for row in split_rows), encoding="utf-8"
        )
        # The same rows, same split, with layout retained for LPRNet.
        (output / f"{split}.tsv").write_text(
            "".join(f"{row['image']}\t{row['text']}\t{row['layout']}\n" for row in split_rows), encoding="utf-8"
        )
    with (output / "rejected.tsv").open("w", encoding="utf-8", newline="\n") as stream:
        for line_no, image_ref, reason in rejected:
            stream.write(f"{line_no}\t{image_ref}\t{reason}\n")
    split_summary = {
        name: {"samples": len(split_rows), "video_ids": sorted({row["video_id"] for row in split_rows if row["video_id"]})}
        for name, split_rows in splits.items()
    }
    if test_ratio is not None:
        (output / "video_splits.json").write_text(json.dumps(split_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"accepted": len(rows), **{name: len(value) for name, value in splits.items()},
            "rejected": len(rejected), "output": str(output), "splits": split_summary}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    yolo = subparsers.add_parser("check-yolo", help="Validate YOLO detection labels for M1/M2/M4")
    yolo.add_argument("--root", "--dataset", dest="root", type=Path, required=True)
    yolo.add_argument("--task", "--model", dest="task", choices=tuple(YOLO_CLASSES), required=True)
    ocr = subparsers.add_parser("prep-ocr", help="Normalize M3 OCR labels and create train/val manifests")
    ocr.add_argument("--labels", type=Path, required=True)
    ocr.add_argument("--output-dir", type=Path, required=True)
    ocr.add_argument("--images-dir", type=Path)
    ocr.add_argument("--rules", type=Path, default=Path("configs/plate_rules.yaml"))
    ocr.add_argument("--val-ratio", type=float, default=0.15)
    ocr.add_argument("--test-ratio", type=float, default=None,
                     help="Bật split train/val/test 70/15/15 theo video_id; output gồm manifest chung 3 cột")
    ocr.add_argument("--video-id-manifest", type=Path,
                     help="TSV image_path<TAB>video_id khi video_id không có trong cột TSV hoặc thư mục ảnh")
    ocr.add_argument("--seed", type=int, default=42)
    m1 = subparsers.add_parser("prep-yolo", help="Write YOLO/D-FINE-compatible data.yaml; optionally split images/all by video_id")
    m1.add_argument("--root", type=Path, required=True)
    m1.add_argument("--task", choices=tuple(YOLO_CLASSES), default="m1")
    m1.add_argument("--output", type=Path)
    m1.add_argument("--video-id-manifest", type=Path, help="TSV image_path<TAB>video_id for flat raw image trees")
    m1.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "check-yolo":
            report = check_yolo_dataset(args.root, args.task)
        elif args.command == "prep-ocr":
            report = prepare_ocr_dataset(
                args.labels, args.output_dir, rules_path=args.rules, images_dir=args.images_dir,
                val_ratio=args.val_ratio, test_ratio=args.test_ratio,
                video_id_manifest=args.video_id_manifest, seed=args.seed,
            )
        elif args.command == "prep-yolo":
            report = prepare_yolo_dataset(args.root, args.task, output=args.output,
                                          video_id_manifest=args.video_id_manifest, seed=args.seed)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if args.command == "check-yolo" and not report["ok"]:
            return 1
        return 0
    except (OSError, ValueError, yaml.YAMLError) as exc:
        print(f"prepare_datasets: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
