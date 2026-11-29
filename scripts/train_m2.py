"""Train M2 YOLO11n on the serve-time 320x320 plate ROI dataset."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

try:
    from ._training_common import (
        LOGGER,
        dataset_description,
        load_yaml,
        next_run_dir,
        repo_path,
        write_dataset_yaml,
        write_train_meta,
    )
except ImportError:  # ``python scripts/train_m2.py``
    from _training_common import (
        LOGGER,
        dataset_description,
        load_yaml,
        next_run_dir,
        repo_path,
        write_dataset_yaml,
        write_train_meta,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train M2 YOLO11n per §6.4.")
    parser.add_argument("--cfg", type=Path, default=Path("configs/training/m2_plate.yaml"))
    parser.add_argument("--data", type=Path, default=None, help="Optional YOLO dataset YAML; defaults to the dataset paths in --cfg.")
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", default="0", help="Ultralytics device, such as 0, 0,1, or cpu.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--project", type=Path, default=Path("runs/train"))
    parser.add_argument("--name", default="m2_plate")
    parser.add_argument("--dry-run", action="store_true", help="Validate configuration and dataset paths without importing Ultralytics.")
    return parser


def _training_arguments(config: dict[str, Any], args: argparse.Namespace, data_yaml: Path, run_dir: Path) -> dict[str, Any]:
    return {
        "data": str(data_yaml),
        "task": config.get("task", "detect"),
        "imgsz": 320,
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
        "hsv_v": float(config["hsv_v"]),
        "degrees": float(config["degrees"]),
        "perspective": float(config["perspective"]),
        "scale": float(config["scale"]),
        "fliplr": 0.0,
        "flipud": 0.0,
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
        if int(config.get("nc", -1)) != 2:
            raise ValueError(f"M2 configuration must define exactly two classes: {config_path}")
        _, dataset_root, splits, names = dataset_description(config, args.data)
        if len(names) != 2 or names != ["plate_1line", "plate_2line"]:
            raise ValueError(f"M2 classes must be [plate_1line, plate_2line], got {names}")
        for split in ("train", "val", "test"):
            label_dir = dataset_root / split / "labels"
            if not label_dir.is_dir():
                raise FileNotFoundError(f"M2 {split} labels directory not found: {label_dir}")

        run_dir = next_run_dir(args.project, args.name)
        run_dir.mkdir(parents=True, exist_ok=False)
        data_yaml = write_dataset_yaml(
            run_dir,
            dataset_root,
            splits["train"],
            splits["val"],
            splits["test"],
            names,
        )
        (run_dir / "training_config.yaml").write_text(config_path.read_text(encoding="utf-8"), encoding="utf-8")
        train_args = _training_arguments(config, args, data_yaml, run_dir)
        write_train_meta(
            run_dir,
            {
                "model": config["model"],
                "dataset_root": str(dataset_root),
                "train": str(splits["train"]),
                "val": str(splits["val"]),
                "test": str(splits["test"]),
                "class_names": names,
                "train_arguments": train_args,
                "dry_run": bool(args.dry_run),
            },
        )
        LOGGER.info("M2 dataset: %s", dataset_root)
        LOGGER.info("M2 train/val/test: %s / %s / %s", splits["train"], splits["val"], splits["test"])
        LOGGER.info("M2 imgsz=%d fliplr=0.0 flipud=0.0; run output=%s", train_args["imgsz"], run_dir)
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
        LOGGER.error("M2 training setup failed: %s", exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
