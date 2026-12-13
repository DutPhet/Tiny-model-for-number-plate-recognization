"""Shared file, path, and JSON helpers for offline evaluation scripts."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
for candidate in (str(ROOT), str(SRC)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)
for stream in (sys.stdout, sys.stderr):
    reconfigure = getattr(stream, "reconfigure", None)
    if callable(reconfigure):
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            pass


def resolve_repo_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def default_model_weight(weights_dir: str | Path, module: str, arch: str) -> Path:
    """Resolve a canonical weight path without importing the Web Demo registry."""
    from edge_alpr.model_paths import default_weight_path

    return default_weight_path(resolve_repo_path(weights_dir), module, arch)


def ensure_report_dirs(out_dir: str | Path) -> dict[str, Path]:
    root = resolve_repo_path(out_dir)
    paths = {name: root / name for name in ("metrics", "benchmarks", "pipeline", "tables", "figures", "errors")}
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def jsonable(value: Any) -> Any:
    try:
        import numpy as np
    except ImportError:  # pragma: no cover - NumPy is a core project dependency.
        np = None
    if np is not None:
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list, set)):
        return [jsonable(item) for item in value]
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return jsonable(value.to_dict())
    return value


def write_json(path: str | Path, payload: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(jsonable(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return target


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_yaml_mapping(path: str | Path) -> dict[str, Any]:
    import yaml

    source = resolve_repo_path(path)
    value = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping in {source}")
    return value



def normalize_plate_key(value: Any) -> str:
    """Normalize a plate string for exact text comparisons in evaluation reports."""
    return "".join(char for char in str(value or "").upper().replace("Đ", "D") if char.isalnum())
