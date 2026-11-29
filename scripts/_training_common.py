"""Shared path and dataset helpers for the YOLO training entry points."""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
LOGGER = logging.getLogger("edge_alpr.training")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def repo_path(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    return candidate.resolve() if candidate.is_absolute() else (ROOT / candidate).resolve()


def load_yaml(path: str | Path) -> dict[str, Any]:
    source = repo_path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Configuration file not found: {source}")
    with source.open("r", encoding="utf-8-sig") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping in {source}")
    return value


def resolve_split(value: Any, dataset_root: Path, split_name: str) -> Path:
    if isinstance(value, list):
        raise ValueError(f"{split_name} must be one image directory, got a list")
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Dataset config is missing {split_name!r}")
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (dataset_root / path).resolve()


def dataset_description(
    train_config: dict[str, Any],
    data_override: str | Path | None,
) -> tuple[dict[str, Any], Path, dict[str, Path], list[str]]:
    data = load_yaml(data_override) if data_override else train_config
    root_value = data.get("path")
    if not isinstance(root_value, str) or not root_value.strip():
        raise ValueError("Dataset YAML must define a non-empty 'path'")
    dataset_root = repo_path(root_value)
    splits = {name: resolve_split(data.get(name), dataset_root, name) for name in ("train", "val", "test")}
    names_value = data.get("names", train_config.get("names"))
    if isinstance(names_value, dict):
        try:
            names = [str(names_value[index]) for index in range(len(names_value))]
        except KeyError as exc:
            raise ValueError("Dataset class names must use consecutive indexes starting at 0") from exc
    elif isinstance(names_value, list):
        names = [str(name) for name in names_value]
    else:
        raise ValueError("Dataset config must define class 'names' as a list or indexed mapping")
    if not names:
        raise ValueError("Dataset class names cannot be empty")
    configured_nc = data.get("nc", train_config.get("nc", len(names)))
    if int(configured_nc) != len(names):
        raise ValueError(f"Dataset nc={configured_nc} does not match {len(names)} class names")
    for split_name, path in splits.items():
        if not path.is_dir():
            raise FileNotFoundError(f"Dataset {split_name} directory not found: {path}")
    return data, dataset_root, splits, names


def write_dataset_yaml(
    run_dir: Path,
    dataset_root: Path,
    train_path: Path,
    val_path: Path,
    test_path: Path,
    names: list[str],
) -> Path:
    path = run_dir / "dataset.yaml"
    payload = {
        "path": str(dataset_root),
        "train": str(train_path),
        "val": str(val_path),
        "test": str(test_path),
        "nc": len(names),
        "names": names,
    }
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        yaml.safe_dump(payload, stream, sort_keys=False, allow_unicode=True)
    return path


def next_run_dir(project: str | Path, name: str) -> Path:
    project_dir = repo_path(project)
    candidate = project_dir / name
    suffix = 2
    while candidate.exists():
        candidate = project_dir / f"{name}{suffix}"
        suffix += 1
    return candidate


def prepare_run_dir(run_dir: Path, config_path: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(config_path, run_dir / "training_config.yaml")


def write_train_meta(run_dir: Path, payload: dict[str, Any]) -> Path:
    path = run_dir / "train_meta.json"
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return path


def image_files(directory: Path) -> list[Path]:
    return sorted(path for path in directory.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)

