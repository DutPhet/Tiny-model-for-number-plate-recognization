"""Lightweight dataset validators and manifest preparation for M1–M3."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import shutil
import sys
import math
from typing import Any, Sequence

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from edge_alpr.types import PLATE_LAYOUTS, VEHICLE_CLASSES


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
YOLO_CLASSES: dict[str, tuple[str, ...]] = {
    "m1": VEHICLE_CLASSES,
    "m2": PLATE_LAYOUTS,
}
YOLO_INPUT_HW: dict[str, tuple[int, int]] = {
    "m1": (384, 640),
    "m2": (384, 384),
}
YOLO_IMAGE_SCOPE: dict[str, str] = {
    "m1": "full_frame",
    "m2": "vehicle_roi",
}


def _resolve(path: str | Path) -> Path:
    value = Path(path).expanduser()
    return value.resolve() if value.is_absolute() else (ROOT / value).resolve()


def check_yolo_dataset(root: str | Path, task: str) -> dict[str, Any]:
    """Validate YOLO detect directory layout and normalized label rows."""
    if task not in YOLO_CLASSES:
        raise ValueError("task phải là m1 hoặc m2")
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
        raise ValueError("task phải là m1 hoặc m2")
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


def sanitize_yolo_labels(dataset_root: str | Path, *, num_classes: int = 4,
                         min_size: float = 1e-5) -> dict[str, int]:
    """Drop malformed/empty boxes and clamp finite normalized coordinates."""
    root = _resolve(dataset_root)
    if num_classes < 1 or not math.isfinite(min_size) or min_size <= 0:
        raise ValueError("num_classes and min_size must be positive")
    files = sorted((root / "labels").rglob("*.txt")) if (root / "labels").is_dir() else []
    kept = dropped = 0
    for path in files:
        rows: list[str] = []
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            fields = line.split()
            try:
                if len(fields) != 5:
                    raise ValueError
                raw_class = float(fields[0])
                values = [float(item) for item in fields[1:]]
                if (not math.isfinite(raw_class) or not raw_class.is_integer()
                        or not 0 <= int(raw_class) < num_classes
                        or not all(math.isfinite(value) for value in values)):
                    raise ValueError
                cx, cy, width, height = (min(1.0, max(0.0, value)) for value in values)
                if width < min_size or height < min_size:
                    raise ValueError
                rows.append(f"{int(raw_class)} {cx:.6f} {cy:.6f} {width:.6f} {height:.6f}")
                kept += 1
            except ValueError:
                dropped += 1
        path.write_text(("\n".join(rows) + "\n") if rows else "", encoding="utf-8")
    return {"label_files": len(files), "kept_boxes": kept, "dropped_boxes": dropped}


def remap_m1_labels(dataset_root: str | Path) -> dict[str, Any]:
    """Remap the known legacy bus/car/motorcycle/truck order to canonical M1 IDs."""
    root = _resolve(dataset_root)
    yaml_path = root / "data.yaml"
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Missing M1 data.yaml: {yaml_path}")
    config = yaml.safe_load(yaml_path.read_text(encoding="utf-8-sig")) or {}
    raw_names = config.get("names", [])
    names = [str(raw_names[index]).strip() for index in sorted(raw_names)] if isinstance(raw_names, dict) else [str(name).strip() for name in raw_names]
    target = list(VEHICLE_CLASSES)
    if names == target:
        return {"remapped": False, "class_names": target, "label_files": 0}
    if len(names) != len(target) or set(names) != set(target):
        raise ValueError(f"Unsupported M1 source class order: {names}")
    class_map = {index: target.index(name) for index, name in enumerate(names)}
    files = sorted((root / "labels").rglob("*.txt")) if (root / "labels").is_dir() else []
    for path in files:
        output = []
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            fields = line.split()
            if not fields:
                continue
            old_id = int(fields[0])
            if old_id not in class_map:
                raise ValueError(f"Class id {old_id} is outside the declared names in {path}")
            fields[0] = str(class_map[old_id])
            output.append(" ".join(fields))
        path.write_text(("\n".join(output) + "\n") if output else "", encoding="utf-8")
    config["nc"] = len(target)
    config["names"] = target
    yaml_path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return {"remapped": True, "class_names": target, "label_files": len(files)}


def merge_day_night_dataset(day_dir: str | Path, night_dir: str | Path, output_dir: str | Path,
                            *, day_train_max: int = 5000, night_repeat: int = 1,
                            seed: int = 42) -> dict[str, Any]:
    """Merge normalized M1 day/night YOLO splits while preserving all source files."""
    day, night, output = _resolve(day_dir), _resolve(night_dir), _resolve(output_dir)
    if not day.is_dir() or not night.is_dir():
        raise FileNotFoundError(f"Both day and night datasets must exist: {day}, {night}")
    if day_train_max < 0 or night_repeat < 1:
        raise ValueError("day_train_max must be >= 0 and night_repeat must be >= 1")
    rng = random.Random(seed)
    totals = {"train": 0, "val": 0, "test": 0}

    def class_map(source: Path) -> dict[int, int]:
        path = source / "data.yaml"
        cfg = yaml.safe_load(path.read_text(encoding="utf-8-sig")) if path.is_file() else {}
        names = (cfg or {}).get("names", list(VEHICLE_CLASSES))
        names = [str(names[index]) for index in sorted(names)] if isinstance(names, dict) else [str(name) for name in names]
        if set(names) != set(VEHICLE_CLASSES):
            raise ValueError(f"Invalid M1 class names in {path}: {names}")
        return {index: VEHICLE_CLASSES.index(name) for index, name in enumerate(names)}

    for source_name, source in (("day", day), ("night", night)):
        mapping = class_map(source)
        for split in ("train", "val", "test"):
            source_split = "valid" if split == "val" and not (source / "images" / "val").is_dir() else split
            image_dir = source / "images" / source_split
            label_dir = source / "labels" / source_split
            if not image_dir.is_dir():
                continue
            pairs = [(image, label_dir / f"{image.stem}.txt") for image in sorted(image_dir.rglob("*"))
                     if image.is_file() and image.suffix.lower() in IMAGE_SUFFIXES]
            if source_name == "day" and split == "train" and day_train_max and len(pairs) > day_train_max:
                pairs = sorted(rng.sample(pairs, day_train_max))
            for pair_index, (image, label) in enumerate(pairs):
                repeats = night_repeat if source_name == "night" and split == "train" else 1
                for repeat_index in range(repeats):
                    stem = f"{source_name}_{repeat_index + 1}_" if repeats > 1 else f"{source_name}_"
                    target_stem = f"{stem}{pair_index:06d}_{image.stem}"
                    image_out = output / "images" / split / f"{target_stem}{image.suffix.lower()}"
                    label_out = output / "labels" / split / f"{target_stem}.txt"
                    image_out.parent.mkdir(parents=True, exist_ok=True)
                    label_out.parent.mkdir(parents=True, exist_ok=True)
                    if image_out.exists() or label_out.exists():
                        raise FileExistsError(f"Refusing to overwrite merged sample: {target_stem}")
                    shutil.copy2(image, image_out)
                    if label.is_file():
                        mapped = []
                        for line in label.read_text(encoding="utf-8-sig").splitlines():
                            fields = line.split()
                            if fields:
                                fields[0] = str(mapping[int(fields[0])])
                                mapped.append(" ".join(fields))
                        label_out.write_text(("\n".join(mapped) + "\n") if mapped else "", encoding="utf-8")
                    else:
                        label_out.write_text("", encoding="utf-8")
                    totals[split] += 1
    _write_yolo_data_yaml(output / "data.yaml", output, "m1", {
        split: output / "images" / split for split, count in totals.items() if count or split in {"train", "val"}
    })
    return {"output": str(output), "images_by_split": totals}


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




def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    yolo = subparsers.add_parser("check-yolo", help="Validate YOLO detection labels for M1/M2")
    yolo.add_argument("--root", "--dataset", dest="root", type=Path, required=True)
    yolo.add_argument("--task", "--model", dest="task", choices=tuple(YOLO_CLASSES), required=True)
    m1 = subparsers.add_parser("prep-yolo", help="Write YOLO/D-FINE-compatible data.yaml; optionally split images/all by video_id")
    m1.add_argument("--root", type=Path, required=True)
    m1.add_argument("--task", choices=tuple(YOLO_CLASSES), default="m1")
    m1.add_argument("--output", type=Path)
    m1.add_argument("--video-id-manifest", type=Path, help="TSV image_path<TAB>video_id for flat raw image trees")
    m1.add_argument("--seed", type=int, default=42)
    remap = subparsers.add_parser("remap", help="Remap a legacy M1 class ordering to car/motorcycle/truck/bus")
    remap.add_argument("--root", type=Path, required=True)
    sanitize = subparsers.add_parser("sanitize", help="Drop invalid YOLO boxes and clamp normalized coordinates")
    sanitize.add_argument("--root", type=Path, required=True)
    sanitize.add_argument("--num-classes", type=int, default=4)
    sanitize.add_argument("--min-size", type=float, default=1e-5)
    merge = subparsers.add_parser("merge-day-night", help="Merge M1 day/night splits without changing source data")
    merge.add_argument("--day-dir", type=Path, required=True)
    merge.add_argument("--night-dir", type=Path, required=True)
    merge.add_argument("--output-dir", type=Path, required=True)
    merge.add_argument("--day-train-max", type=int, default=5000)
    merge.add_argument("--night-repeat", type=int, default=1)
    merge.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "check-yolo":
            report = check_yolo_dataset(args.root, args.task)
        elif args.command == "prep-yolo":
            report = prepare_yolo_dataset(args.root, args.task, output=args.output,
                                          video_id_manifest=args.video_id_manifest, seed=args.seed)
        elif args.command == "remap":
            report = remap_m1_labels(args.root)
        elif args.command == "sanitize":
            report = sanitize_yolo_labels(args.root, num_classes=args.num_classes, min_size=args.min_size)
        else:
            report = merge_day_night_dataset(args.day_dir, args.night_dir, args.output_dir,
                                             day_train_max=args.day_train_max, night_repeat=args.night_repeat,
                                             seed=args.seed)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if args.command == "check-yolo" and not report["ok"]:
            return 1
        return 0
    except (OSError, ValueError, yaml.YAMLError) as exc:
        print(f"prepare_m1_data: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
