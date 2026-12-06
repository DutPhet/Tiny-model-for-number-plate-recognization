"""Vietnamese plate normalization, validation, class priors and display rules."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import re
from typing import Any

from edge_alpr.types import PLATE_CHARSET


VALID_PLATE_LETTERS = "ABCDEFGHKLMNPRSTUVXYZ"
_DEFAULT_T1 = re.compile(rf"^[1-9][0-9][{VALID_PLATE_LETTERS}]{{1,2}}[0-9]{{4,5}}$")
_DEFAULT_T2 = re.compile(rf"^[1-9][0-9](?:[{VALID_PLATE_LETTERS}]|MD)[0-9][0-9]{{4,5}}$")
TEMPLATE_T1_RE = _DEFAULT_T1
TEMPLATE_T2_RE = _DEFAULT_T2
_SHAPE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ONE_LETTER", re.compile(rf"^[1-9][0-9][{VALID_PLATE_LETTERS}][0-9]{{4,5}}$")),
    ("TWO_LETTER", re.compile(rf"^(?!\d{{2}}MD)[1-9][0-9][{VALID_PLATE_LETTERS}]{{2}}[0-9]{{4,5}}$")),
    ("MOTO_OLD", _DEFAULT_T2),
)
_MD_DISPLAY = re.compile(r"^\d{2}MD\d{5,6}$")
_MOTO_OLD_DISPLAY = re.compile(rf"^\d{{2}}[{VALID_PLATE_LETTERS}]\d{{6}}$")
_AMBIGUOUS_8 = re.compile(rf"^\d{{2}}[{VALID_PLATE_LETTERS}]\d{{5}}$")
_ONE_LETTER = re.compile(rf"^\d{{2}}[{VALID_PLATE_LETTERS}]\d{{4,5}}$")
_TWO_LETTER = re.compile(rf"^\d{{2}}[{VALID_PLATE_LETTERS}]{{2}}\d{{4,5}}$")


@dataclass(frozen=True, slots=True)
class PlateValidationResult:
    """Normalized plate text and the results of each validation stage."""

    clean: str
    valid: bool
    rejected_reason: str | None
    unsupported_format: bool
    province_known: bool
    shapes: tuple[str, ...]
    prior_match: bool

    def __eq__(self, other: object) -> bool:
        """Compare result fields, with legacy reason comparisons kept compatible."""
        if isinstance(other, PlateValidationResult):
            return (
                self.clean,
                self.valid,
                self.rejected_reason,
                self.unsupported_format,
                self.province_known,
                self.shapes,
                self.prior_match,
            ) == (
                other.clean,
                other.valid,
                other.rejected_reason,
                other.unsupported_format,
                other.province_known,
                other.shapes,
                other.prior_match,
            )
        if other is None:
            return self.valid
        if isinstance(other, str):
            return self.rejected_reason == other
        return NotImplemented

    __hash__ = None


def normalize_plate_text(raw: str) -> str:
    """Uppercase OCR text, transliterate ``Đ`` to ``D``, and strip separators."""
    normalized = str(raw).upper().replace("Đ", "D")
    return re.sub(r"[^A-Z0-9]", "", normalized)


# Kept as the established alias used by older pipeline clients.
clean_plate_text = normalize_plate_text


def _foreign_pattern(rules_cfg: Mapping[str, Any]) -> re.Pattern[str] | None:
    raw_series = rules_cfg.get("foreign_series", rules_cfg.get("unsupported_series", ["NG", "NN", "CV", "QT"]))
    if not isinstance(raw_series, Sequence) or isinstance(raw_series, (str, bytes)):
        raise ValueError("foreign_series phải là danh sách ký hiệu")
    series = [str(value).upper() for value in raw_series if str(value)]
    if not series:
        return None
    series_alt = "|".join(re.escape(value) for value in series)
    return re.compile(
        rf"^[1-9][0-9](?:[0-9]{{3}}(?:{series_alt})[0-9]{{2}}|(?:{series_alt})[0-9]{{5}})$"
    )


def build_foreign_plate_regex(foreign_series: Sequence[str]) -> re.Pattern[str]:
    """Build the dynamic foreign/diplomatic plate pattern for both series orders."""
    pattern = _foreign_pattern({"foreign_series": foreign_series})
    return pattern if pattern is not None else re.compile(r"(?!)")


def is_unsupported_foreign_plate(clean: str, rules_cfg: Mapping[str, Any]) -> bool:
    """Check foreign series before allowed-character and domestic-template gates."""
    pattern = _foreign_pattern(rules_cfg)
    return bool(pattern is not None and pattern.fullmatch(normalize_plate_text(clean)))


def _configured_regex(
    rules_cfg: Mapping[str, Any], key: str, fallback: re.Pattern[str]
) -> re.Pattern[str]:
    value = rules_cfg.get(key)
    if value is None:
        return fallback
    try:
        return re.compile(str(value))
    except re.error as exc:
        raise ValueError(f"{key} không phải regex hợp lệ: {exc}") from exc


def _result(
    clean: str,
    *,
    valid: bool,
    reason: str | None = None,
    unsupported: bool = False,
    province_known: bool = True,
    shapes: tuple[str, ...] = (),
    prior_match: bool = True,
) -> PlateValidationResult:
    return PlateValidationResult(
        clean=clean,
        valid=valid,
        rejected_reason=reason,
        unsupported_format=unsupported,
        province_known=province_known,
        shapes=shapes,
        prior_match=prior_match,
    )


def _validate_vn_plate_result(
    raw_text: str,
    rules_cfg: Mapping[str, Any],
    vehicle_class: str | None = None,
) -> PlateValidationResult:
    """Normalize and validate a plate, retaining shape, province and prior evidence."""
    clean = normalize_plate_text(raw_text)
    if not clean:
        return _result(clean, valid=False, reason="no_template")

    foreign = _foreign_pattern(rules_cfg)
    if foreign is not None and foreign.fullmatch(clean):
        return _result(
            clean,
            valid=False,
            reason="unsupported_format",
            unsupported=True,
        )

    if any(character not in PLATE_CHARSET for character in clean):
        return _result(clean, valid=False, reason="no_template")

    t1_pattern = _configured_regex(rules_cfg, "t1_regex", _DEFAULT_T1)
    t2_pattern = _configured_regex(rules_cfg, "t2_regex", _DEFAULT_T2)
    enabled_templates = rules_cfg.get("enabled_templates")
    matched_t1 = (
        (enabled_templates is None or "T1" in enabled_templates)
        and t1_pattern.fullmatch(clean) is not None
    )
    matched_t2 = (
        (enabled_templates is None or "T2" in enabled_templates)
        and t2_pattern.fullmatch(clean) is not None
    )
    if not (matched_t1 or matched_t2):
        return _result(clean, valid=False, reason="no_template")

    province_check = str(rules_cfg.get("province_check", "warn")).lower()
    if province_check not in {"off", "warn", "strict"}:
        raise ValueError("province_check phải là off, warn hoặc strict")
    province_known = True
    if province_check != "off":
        province_codes = {str(code) for code in rules_cfg.get("province_codes", ())}
        province_known = clean[:2] in province_codes
        if not province_known and province_check == "strict":
            return _result(
                clean,
                valid=False,
                reason="province_unknown",
                province_known=False,
            )

    shapes = tuple(name for name, pattern in _SHAPE_PATTERNS if pattern.fullmatch(clean))
    prior_table = rules_cfg.get("class_template_prior", {})
    prior_match = True
    if vehicle_class is not None and isinstance(prior_table, Mapping) and vehicle_class in prior_table:
        allowed = {str(shape) for shape in prior_table[vehicle_class]}
        prior_match = bool(set(shapes).intersection(allowed))
    return _result(
        clean,
        valid=True,
        province_known=province_known,
        shapes=shapes,
        prior_match=prior_match,
    )


def _uses_legacy_rules_schema(rules_cfg: Mapping[str, Any]) -> bool:
    """Detect the existing JSON contract whose callers expect reason-or-None."""
    return (
        "enabled_templates" in rules_cfg
        and "foreign_series" not in rules_cfg
        and "t1_regex" not in rules_cfg
        and "t2_regex" not in rules_cfg
    )


def validate_vn_plate(
    raw_text: str,
    rules_cfg: Mapping[str, Any] | None = None,
    vehicle_class: str | None = None,
) -> PlateValidationResult | str | None:
    """Validate a plate and report detailed fields for the v4.1 YAML rules.

    Legacy JSON rule documents keep their historical reason-or-``None`` return
    contract so the existing pipeline remains compatible during config migration.
    """
    config = rules_cfg or {}
    result = _validate_vn_plate_result(raw_text, config, vehicle_class)
    if _uses_legacy_rules_schema(config):
        return result.rejected_reason
    return result


def is_valid_vn_plate(raw_text: str, rules_cfg: Mapping[str, Any] | None = None) -> bool:
    """Boolean wrapper around :func:`validate_vn_plate`."""
    result = validate_vn_plate(raw_text, rules_cfg)
    if isinstance(result, PlateValidationResult):
        return result.valid
    return result is None


def compute_prior_mult(
    clean: str,
    vehicle_class: str,
    plate_rules: Mapping[str, Any],
    prior_mismatch_mult: float = 0.5,
) -> float:
    """Return the soft class-prior multiplier used by the plate voter."""
    result = _validate_vn_plate_result(clean, plate_rules, vehicle_class)
    return 1.0 if result.prior_match else float(prior_mismatch_mult)


def _format_car(clean: str) -> str:
    prefix, digits = clean[:3], clean[3:]
    if len(digits) == 5:
        return f"{prefix}-{digits[:3]}.{digits[3:]}"
    if len(digits) == 4:
        return f"{prefix}-{digits}"
    return clean


def _format_car_two_letter(clean: str) -> str:
    prefix, digits = clean[:4], clean[4:]
    if len(digits) == 5:
        return f"{prefix}-{digits[:3]}.{digits[3:]}"
    if len(digits) == 4:
        return f"{prefix}-{digits}"
    return clean


def _format_moto_old(clean: str) -> str:
    province = clean[:2]
    if clean[2:4] == "MD":
        series, rest = "MD", clean[4:]
    else:
        series, rest = clean[2], clean[3:]
    if not rest:
        return clean
    series_digit, tail = rest[0], rest[1:]
    if len(tail) == 5:
        return f"{province}-{series}{series_digit} {tail[:3]}.{tail[3:]}"
    if len(tail) == 4:
        return f"{province}-{series}{series_digit} {tail}"
    return clean


def _format_moto_two_letter(clean: str) -> str:
    province, letters, digits = clean[:2], clean[2:4], clean[4:]
    if len(digits) == 5:
        return f"{province}-{letters} {digits[:3]}.{digits[3:]}"
    if len(digits) == 4:
        return f"{province}-{letters} {digits}"
    return clean


def format_plate_display(
    clean: str,
    vehicle_class: str | None = None,
    moto_old_display_classes: Sequence[str] | Mapping[str, Any] = ("motorcycle",),
) -> str:
    """Format clean plate text using stable vehicle class where shapes are ambiguous."""
    text = normalize_plate_text(clean)
    if isinstance(moto_old_display_classes, Mapping):
        display_classes = moto_old_display_classes.get("moto_old_display_classes", ("motorcycle",))
    else:
        display_classes = moto_old_display_classes
    moto_classes = {str(name) for name in display_classes}

    if _MD_DISPLAY.fullmatch(text):
        return _format_moto_old(text)
    if _MOTO_OLD_DISPLAY.fullmatch(text):
        return _format_moto_old(text)
    if _AMBIGUOUS_8.fullmatch(text):
        return _format_moto_old(text) if vehicle_class in moto_classes else _format_car(text)
    if _TWO_LETTER.fullmatch(text):
        return (
            _format_moto_two_letter(text)
            if vehicle_class == "motorcycle"
            else _format_car_two_letter(text)
        )
    if _ONE_LETTER.fullmatch(text):
        return _format_car(text)
    return text


__all__ = [
    "PlateValidationResult",
    "build_foreign_plate_regex",
    "clean_plate_text",
    "compute_prior_mult",
    "format_plate_display",
    "is_unsupported_foreign_plate",
    "is_valid_vn_plate",
    "normalize_plate_text",
    "validate_vn_plate",
]
