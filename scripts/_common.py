"""Shared helpers for deterministic data preparation and calibration scripts."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import os
import re
import sys
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def configure_cli_encoding() -> None:
    """Keep Unicode argparse help/log messages usable in Windows console hosts."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


def load_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8-sig") as stream:
            return json.load(stream)
    except OSError as exc:
        raise ValueError(f"Cannot read JSON file {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_with_sha256(payload: Mapping[str, Any], field: str = "sha256") -> dict[str, Any]:
    result = dict(payload)
    result.pop(field, None)
    result[field] = sha256_bytes(canonical_json_bytes(result))
    return result


def write_json(path: Path, payload: Any, *, refuse_existing: bool = False) -> None:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if refuse_existing and path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {path}")
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
        if refuse_existing and path.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {path}")
        os.replace(temp_name, path)
    finally:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass


def guard_processed_path(path: Path, *, allow_processed: bool = False) -> None:
    resolved = path.expanduser().resolve()
    processed = (REPO_ROOT / "data" / "processed").resolve()
    try:
        resolved.relative_to(processed)
    except ValueError:
        return
    if not allow_processed:
        raise ValueError(
            f"Output under {processed} is disabled by default; choose a separate output directory "
            "or pass --allow-processed explicitly."
        )


def ensure_empty_or_new_dir(path: Path, *, allow_processed: bool = False) -> Path:
    guard_processed_path(path, allow_processed=allow_processed)
    resolved = path.expanduser().resolve()
    if resolved.exists() and any(resolved.iterdir()):
        raise FileExistsError(f"Output directory is not empty; refusing to overwrite: {resolved}")
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def _decode_csv_value(value: str) -> Any:
    stripped = value.strip()
    if not stripped:
        return ""
    if stripped[:1] in "[{\"" or stripped in {"true", "false", "null"}:
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return value
    try:
        return float(stripped) if "." in stripped else int(stripped)
    except ValueError:
        return value


def load_manifest_records(path: Path) -> list[dict[str, Any]]:
    """Load JSON/JSONL/CSV records and flatten video/group frame collections."""
    path = path.expanduser().resolve()
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            source: Any = [
                {key: _decode_csv_value(value) for key, value in row.items() if key is not None}
                for row in csv.DictReader(stream)
            ]
    elif suffix in {".jsonl", ".ndjson"}:
        source = []
        with path.open("r", encoding="utf-8-sig") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    source.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
    else:
        source = load_json(path)

    if isinstance(source, list):
        items = source
    elif isinstance(source, Mapping):
        items = None
        for key in ("records", "samples", "items", "videos", "groups"):
            if isinstance(source.get(key), list):
                items = source[key]
                break
        if items is None:
            raise ValueError(f"Manifest {path} must be a list or contain records/samples/items/videos/groups.")
    else:
        raise ValueError(f"Manifest {path} must contain an object or list.")

    flattened: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, Mapping):
            raise ValueError(f"Every manifest record in {path} must be a JSON object.")
        parent = dict(item)
        children = parent.pop("frames", parent.pop("samples", None))
        if not isinstance(children, list):
            flattened.append(parent)
            continue
        inherited_video = parent.get("video_id", parent.get("id"))
        for child in children:
            if not isinstance(child, Mapping):
                raise ValueError(f"Nested frame record in {path} must be a JSON object.")
            merged = {**parent, **child}
            merged.setdefault("video_id", inherited_video)
            flattened.append(merged)
    return flattened


def records_for_split(payload: Any, split_name: str) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [dict(row) for row in payload if isinstance(row, Mapping)]
    if not isinstance(payload, Mapping):
        raise ValueError("Split file must be a JSON object or list.")
    splits = payload.get("splits")
    if isinstance(splits, Mapping):
        rows = splits.get(split_name, [])
    else:
        rows = payload.get(split_name, [])
    if not isinstance(rows, list):
        raise ValueError(f"Split '{split_name}' must contain a list of records.")
    return [dict(row) for row in rows if isinstance(row, Mapping)]


def resolve_data_path(value: str | Path, *, manifest_path: Path | None = None, base_dir: Path | None = None) -> Path:
    candidate = Path(value).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    bases: list[Path] = []
    if base_dir is not None:
        bases.append(base_dir)
    if manifest_path is not None:
        bases.extend([manifest_path.resolve().parent, REPO_ROOT])
    else:
        bases.append(REPO_ROOT)
    seen: set[Path] = set()
    for base in bases:
        base = base.resolve()
        if base in seen:
            continue
        seen.add(base)
        resolved = (base / candidate).resolve()
        if resolved.exists():
            return resolved
    return (bases[0].resolve() / candidate).resolve() if bases else candidate.resolve()


def record_path(record: Mapping[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def box_xyxy(record: Mapping[str, Any], *keys: str) -> tuple[float, float, float, float] | None:
    """Read an explicit xyxy box; normalized or center-width boxes are not guessed."""
    value: Any = None
    for key in keys:
        if key in record:
            value = record[key]
            break
    if isinstance(value, Mapping):
        if all(key in value for key in ("x1", "y1", "x2", "y2")):
            value = [value["x1"], value["y1"], value["x2"], value["y2"]]
        elif isinstance(value.get("xyxy"), (list, tuple)):
            value = value["xyxy"]
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        result = tuple(float(part) for part in value)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(part) for part in result) or result[2] <= result[0] or result[3] <= result[1]:
        return None
    return result  # type: ignore[return-value]


def vehicle_class(record: Mapping[str, Any]) -> str:
    for key in ("vehicle_class", "class_name", "class"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def iter_vehicle_plate_pairs(record: Mapping[str, Any]) -> Iterable[dict[str, Any]]:
    """Yield canonical per-vehicle/per-plate rows from common annotation shapes."""
    frame_path = record_path(record, "frame_path", "image_path", "image", "frame", "path", "source")
    base: dict[str, Any] = dict(record)
    if frame_path is not None:
        base["frame_path"] = frame_path

    def emit(vehicle: Mapping[str, Any], plate: Mapping[str, Any] | None) -> dict[str, Any] | None:
        vbox = box_xyxy(vehicle, "vehicle_box_xyxy", "vehicle_bbox_xyxy", "box_xyxy", "bbox_xyxy", "box")
        pbox = box_xyxy(plate or {}, "plate_box_xyxy", "plate_bbox_xyxy", "box_xyxy", "bbox_xyxy", "box")
        if pbox is None and plate is not None:
            pbox = box_xyxy(plate, "bbox")
        if vbox is None or pbox is None:
            return None
        out = {**base, **vehicle}
        if plate is not None:
            out.update(plate)
        out["frame_path"] = frame_path
        out["vehicle_box_xyxy"] = vbox
        out["plate_box_xyxy"] = pbox
        out["vehicle_class"] = vehicle_class(vehicle) or vehicle_class(base)
        return out

    vehicles = record.get("vehicles")
    if isinstance(vehicles, list):
        for vehicle in vehicles:
            if not isinstance(vehicle, Mapping):
                continue
            plates = vehicle.get("plates", vehicle.get("plate_boxes", []))
            if isinstance(plates, Mapping):
                plates = [plates]
            if isinstance(plates, list):
                for plate in plates:
                    if isinstance(plate, Mapping):
                        row = emit(vehicle, plate)
                    elif isinstance(plate, (list, tuple)) and len(plate) == 4:
                        row = emit(vehicle, {"plate_box_xyxy": plate})
                    else:
                        row = None
                    if row is not None:
                        yield row
        return

    plates = record.get("plates", record.get("plate_boxes", []))
    if isinstance(plates, Mapping):
        plates = [plates]
    if isinstance(plates, list) and plates:
        for plate in plates:
            if isinstance(plate, Mapping):
                row = emit(record, plate)
            elif isinstance(plate, (list, tuple)) and len(plate) == 4:
                row = emit(record, {"plate_box_xyxy": plate})
            else:
                row = None
            if row is not None:
                yield row
        return

    row = emit(record, record)
    if row is not None:
        yield row


def normalized_plate_text(value: Any) -> str:
    if value is None:
        return ""
    return "".join(char for char in str(value).upper() if char.isalnum())


def metadata_value(record: Mapping[str, Any], names: Iterable[str], default: str = "default") -> str:
    aliases = ("metadata", "conditions", "condition")
    for name in names:
        value = record.get(name)
        if value is None:
            for container_name in aliases:
                nested = record.get(container_name)
                if isinstance(nested, Mapping) and name in nested:
                    value = nested[name]
                    break
        if value is None or value == "":
            continue
        if isinstance(value, bool):
            return "true" if value else "false"
        return re.sub(r"\s+", "_", str(value).strip().lower()) or default
    return default


def deep_merge(base: Mapping[str, Any], updates: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in updates.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = deep_merge(result[key], value)
        elif isinstance(value, Mapping):
            result[key] = deep_merge({}, value)
        else:
            result[key] = value
    return result


def write_profile(path: Path, override: Mapping[str, Any]) -> None:
    guard_processed_path(path)
    current: dict[str, Any] = {}
    if path.exists():
        raw = load_json(path)
        if not isinstance(raw, dict):
            raise ValueError(f"Profile must be a JSON object: {path}")
        current = raw
    current.setdefault("schema_version", 3)
    if current["schema_version"] != 3:
        raise ValueError(f"Profile schema_version must be 3: {path}")
    merged = deep_merge(current, override)
    write_json(path, merged)
