"""Nạp, ghi đè phân tầng và kiểm tra JSON Schema cho cấu hình `AlprConfig` (§2.1)."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jsonschema


class ConfigError(Exception):
    """Lỗi cấu hình (thiếu tệp, khóa lạ, sai kiểu hoặc sai khoảng giá trị) (§2.1)."""


@dataclass(frozen=True, slots=True)
class AlprConfig:
    """Cấu hình hợp nhất sau khi gộp theo thứ tự ưu tiên và xác thực schema (§2.1)."""

    inference: dict[str, Any]
    model_contracts: dict[str, Any]
    plate_rules: dict[str, Any]
    config_sha256: str
    tier: str | None = None
    profile: str | None = None


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"Không tìm thấy tệp cấu hình bắt buộc: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"Không thể đọc JSON hợp lệ từ {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"Tệp cấu hình phải là JSON object: {path}")
    return data


def _validate_with_schema(instance: dict[str, Any], schema_path: Path, label: str) -> None:
    schema = _load_json(schema_path)
    try:
        jsonschema.validate(instance=instance, schema=schema)
    except jsonschema.ValidationError as exc:
        loc = ".".join(str(p) for p in exc.absolute_path) or "<root>"
        raise ConfigError(f"Lỗi lược đồ tại {label} ({loc}): {exc.message}") from exc


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, val in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(val, dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def compute_config_sha256(
    inference: dict[str, Any],
    model_contracts: dict[str, Any],
    plate_rules: dict[str, Any],
) -> str:
    """Tính SHA-256 trên cấu hình đã chuẩn hóa sau khi gộp (§2.1 mục 5)."""
    payload = json.dumps(
        {
            "inference": inference,
            "model_contracts": model_contracts,
            "plate_rules": plate_rules,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_config(
    config_dir: Path | str = Path("configs"),
    tier: str | None = None,
    profile: str | None = None,
    cli_overrides: dict[str, Any] | None = None,
) -> AlprConfig:
    """Nạp và xác thực cấu hình theo thứ tự: inference -> tier -> profile -> CLI (§2.1)."""
    root = Path(config_dir)
    schemas_dir = root / "schemas"

    inference = _load_json(root / "inference.json")
    _validate_with_schema(inference, schemas_dir / "inference.schema.json", "inference.json")

    model_contracts = _load_json(root / "model_contracts.json")
    _validate_with_schema(
        model_contracts, schemas_dir / "model_contracts.schema.json", "model_contracts.json"
    )

    plate_rules = _load_json(root / "plate_rules.json")
    _validate_with_schema(plate_rules, schemas_dir / "plate_rules.schema.json", "plate_rules.json")

    if tier is not None:
        tier_path = root / "tiers" / f"{tier}.json"
        tier_data = _load_json(tier_path)
        _validate_with_schema(tier_data, schemas_dir / "tier_override.schema.json", f"tiers/{tier}.json")
        inference = _deep_merge(inference, tier_data)

    if profile is not None:
        profile_path = root / "profiles" / f"{profile}.json"
        profile_data = _load_json(profile_path)
        _validate_with_schema(
            profile_data, schemas_dir / "profile_override.schema.json", f"profiles/{profile}.json"
        )
        inference = _deep_merge(inference, profile_data)

    if cli_overrides:
        inference = _deep_merge(inference, cli_overrides)

    # Xác thực lại toàn bộ cấu hình sau khi gộp để chặn khóa lạ / sai miền từ CLI
    _validate_with_schema(inference, schemas_dir / "inference.schema.json", "merged inference")

    sha256 = compute_config_sha256(inference, model_contracts, plate_rules)
    return AlprConfig(
        inference=inference,
        model_contracts=model_contracts,
        plate_rules=plate_rules,
        config_sha256=sha256,
        tier=tier,
        profile=profile,
    )
