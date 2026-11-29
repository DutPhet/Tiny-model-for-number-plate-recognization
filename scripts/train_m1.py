"""Train M1 YOLO11n with deterministic train-only repeat-factor sampling."""

from __future__ import annotations

import argparse
import logging
import math
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

try:
    from ._training_common import (
        LOGGER,
        ROOT,
        dataset_description,
        image_files,
        load_yaml,
        next_run_dir,
        prepare_run_dir,
        repo_path,
        write_dataset_yaml,
        write_train_meta,
    )
except ImportError:  # ``python scripts/train_m1.py``
    from _training_common import (
        LOGGER,
        ROOT,
        dataset_description,
        image_files,
        load_yaml,
        next_run_dir,
        prepare_run_dir,
        repo_path,
        write_dataset_yaml,
        write_train_meta,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train M1 YOLO11n per §6.4.")
    parser.add_argument("--cfg", type=Path, default=Path("configs/training/m1_vehicle.yaml"))
    parser.add_argument("--data", type=Path, default=None, help="Optional YOLO dataset YAML; defaults to the dataset paths in --cfg.")
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", default="0", help="Ultralytics device, such as 0, 0,1, or cpu.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--project", type=Path, default=Path("runs/train"))
    parser.add_argument("--name", default="m1_vehicle")
    parser.add_argument("--dry-run", action="store_true", help="Build the RFS manifest and run metadata without importing Ultralytics.")
    return parser


def _label_classes(label_path: Path, num_classes: int) -> set[int]:
    present: set[int] = set()
    if not label_path.is_file():
        return present
    with label_path.open("r", encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, start=1):
            fields = line.split()
            if not fields:
                continue
            try:
                class_id = int(float(fields[0]))
            except ValueError as exc:
                raise ValueError(f"Invalid class id in {label_path}:{line_no}: {fields[0]!r}") from exc
            if not 0 <= class_id < num_classes:
                raise ValueError(f"Class id {class_id} outside [0, {num_classes - 1}] in {label_path}:{line_no}")
            present.add(class_id)
    return present


def build_repeat_factor_manifest(
    train_images_dir: Path,
    *,
    label_dir: Path,
    class_names: list[str],
    output_path: Path,
    seed: int,
    repeat_threshold: float = 0.1,
) -> tuple[dict[str, dict[str, Any]], int]:
    """Create one path-list entry per deterministic stochastic repeat.

    Image frequency is the fraction of all train images containing a class.
    Images with multiple classes use the maximum repeat factor of those
    classes, following repeat-factor sampling.
    """
    images = image_files(train_images_dir)
    if not images:
        raise ValueError(f"No training images found under {train_images_dir}")

    present_by_image: list[tuple[Path, set[int]]] = []
    image_frequency: Counter[int] = Counter()
    for image in images:
        relative = image.relative_to(train_images_dir)
        label_path = label_dir / relative.with_suffix(".txt")
        present = _label_classes(label_path, len(class_names))
        present_by_image.append((image, present))
        image_frequency.update(present)

    stats: dict[str, dict[str, Any]] = {}
    class_repeat: dict[int, float] = {}
    for class_id, class_name in enumerate(class_names):
        count = image_frequency[class_id]
        frequency = count / len(images)
        repeat = max(1.0, math.sqrt(repeat_threshold / frequency)) if frequency > 0.0 else None
        stats[class_name] = {
            "class_id": class_id,
            "images_with_class": count,
            "frequency": frequency,
            "repeat_factor": repeat,
        }
        if repeat is not None:
            class_repeat[class_id] = repeat

    LOGGER.info("M1 train-only repeat-factor sampling (N=%d images, threshold=%.3f)", len(images), repeat_threshold)
    LOGGER.info("%-16s %12s %12s %14s", "class", "image_count", "f_c", "r_c")
    for class_name, item in stats.items():
        repeat_text = f"{item['repeat_factor']:.4f}" if item["repeat_factor"] is not None else "N/A (f_c=0)"
        LOGGER.info("%-16s %12d %12.6f %14s", class_name, item["images_with_class"], item["frequency"], repeat_text)
        if item["repeat_factor"] is None:
            LOGGER.warning("Class %s is absent from train labels; RFS cannot synthesize examples for it.", class_name)

    rng = random.Random(seed)
    repeated_paths: list[str] = []
    for image, present in present_by_image:
        factor = max((class_repeat[class_id] for class_id in present if class_id in class_repeat), default=1.0)
        repeats = math.floor(factor)
        if rng.random() < factor - repeats:
            repeats += 1
        repeated_paths.extend([str(image.resolve())] * max(1, repeats))
    rng.shuffle(repeated_paths)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.writelines(f"{path}\n" for path in repeated_paths)
    return stats, len(repeated_paths)


def _training_arguments(config: dict[str, Any], args: argparse.Namespace, data_yaml: Path, run_dir: Path) -> dict[str, Any]:
    return {
        "data": str(data_yaml),
        "task": config.get("task", "detect"),
        "imgsz": int(config["imgsz"]),
        "epochs": args.epochs if args.epochs is not None else int(config["epochs"]),
        "patience": int(config["patience"]),
        "batch": args.batch if args.batch is not None else int(config["batch"]),
        "device": args.device,
        "workers": args.workers,
        "optimizer": config["optimizer"],
        "lr0": float(config["lr0"]),
        "lrf": float(config["lrf"]),
        "cos_lr": bool(config["cos_lr"]),
        "warmup_epochs": float(config["warmup_epochs"]),
        "weight_decay": float(config["weight_decay"]),
        "close_mosaic": int(config["close_mosaic"]),
        "mosaic": float(config["mosaic"]),
        "mixup": float(config["mixup"]),
        "hsv_h": float(config["hsv_h"]),
        "hsv_s": float(config["hsv_s"]),
        "hsv_v": float(config["hsv_v"]),
        "degrees": float(config["degrees"]),
        "translate": float(config["translate"]),
        "scale": float(config["scale"]),
        "fliplr": float(config["fliplr"]),
        "flipud": float(config["flipud"]),
        "cls": float(config["cls"]),
        "box": float(config["box"]),
        "dfl": float(config["dfl"]),
        "seed": args.seed if args.seed is not None else int(config["seed"]),
        "deterministic": bool(config["deterministic"]),
        "amp": bool(config["amp"]),
        "project": str(run_dir.parent),
        "name": run_dir.name,
        "exist_ok": True,
        "save": True,
    }


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    try:
        if args.batch is not None and args.batch <= 0:
            raise ValueError("--batch must be a positive integer")
        if args.epochs is not None and args.epochs <= 0:
            raise ValueError("--epochs must be a positive integer")
        if args.workers < 0:
            raise ValueError("--workers must be non-negative")
        config_path = repo_path(args.cfg)
        config = load_yaml(config_path)
        if int(config.get("nc", -1)) != 6:
            raise ValueError(f"M1 configuration must define exactly six classes: {config_path}")
        _, dataset_root, splits, names = dataset_description(config, args.data)
        if len(names) != 6:
            raise ValueError(f"M1 dataset must define six classes, got {len(names)}")
        train_labels = dataset_root / "train" / "labels"
        if not train_labels.is_dir():
            raise FileNotFoundError(f"M1 train labels directory not found: {train_labels}")

        run_name = f"{args.name}_dry_run" if args.dry_run and args.name == "m1_vehicle" else args.name
        run_dir = next_run_dir(args.project, run_name)
        run_dir.mkdir(parents=True, exist_ok=False)
        stats, repeated_count = build_repeat_factor_manifest(
            splits["train"],
            label_dir=train_labels,
            class_names=names,
            output_path=run_dir / "train_rfs.txt",
            seed=args.seed if args.seed is not None else int(config.get("seed", 0)),
        )
        data_yaml = write_dataset_yaml(
            run_dir,
            dataset_root,
            run_dir / "train_rfs.txt",
            splits["val"],
            splits["test"],
            names,
        )
        (run_dir / "training_config.yaml").write_text(config_path.read_text(encoding="utf-8"), encoding="utf-8")
        train_args = _training_arguments(config, args, data_yaml, run_dir)
        meta = {
            "model": config["model"],
            "dataset_root": str(dataset_root),
            "train_images": len(image_files(splits["train"])),
            "train_rfs_entries": repeated_count,
            "train_manifest": str(run_dir / "train_rfs.txt"),
            "val": str(splits["val"]),
            "test": str(splits["test"]),
            "class_stats": stats,
            "train_arguments": train_args,
            "dry_run": bool(args.dry_run),
        }
        write_train_meta(run_dir, meta)
        LOGGER.info("Run output: %s", run_dir)
        LOGGER.info("RFS manifest has %d entries; val/test remain %s / %s", repeated_count, splits["val"], splits["test"])
        if args.dry_run:
            LOGGER.info("Dry run complete; no Ultralytics model was loaded and no source dataset files were changed.")
            return 0

        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("Ultralytics is required for training; install it in the YOLO training environment.") from exc
        model = YOLO(str(config["model"]))
        model.train(**train_args)
        return 0
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        LOGGER.error("M1 training setup failed: %s", exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
