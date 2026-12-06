"""Nạp và kiểm tra cấu hình YAML v5.0 (`AlprConfig`, §2.1)."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from edge_alpr.exceptions import ConfigError
from edge_alpr.types import PLATE_CHARSET, VEHICLE_CLASSES


_PLATE_CLASSES = ("plate_1line", "plate_2line")
_PROVINCE_CODES = frozenset(
    "11 12 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 "
    "34 35 36 37 38 39 40 41 43 47 48 49 50 51 52 53 54 55 56 57 58 59 "
    "60 61 62 63 64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 "
    "82 83 84 85 86 88 89 90 92 93 94 95 97 98 99"
    .split()
)


@dataclass(frozen=True, slots=True)
class AlprConfig:
    """Cấu hình YAML v5.0 sau khi áp dụng override và xác thực (§2.1)."""

    inference: dict[str, Any]
    model_contracts: dict[str, Any]
    plate_rules: dict[str, Any]
    config_sha256: str
    config_dir: Path = Path("configs")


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


def _read_yaml_mapping(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"Không tìm thấy tệp {label}: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"Không thể đọc YAML hợp lệ từ {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"Tệp {label} phải chứa YAML mapping: {path}")
    return data


def _validate_polygon(polygon: Any, name: str) -> None:
    if not isinstance(polygon, list) or len(polygon) < 3:
        raise ConfigError(f"{name} phải có ít nhất 3 đỉnh")
    for index, point in enumerate(polygon):
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ConfigError(f"{name}[{index}] phải là cặp tọa độ [x, y]")
        for coordinate in point:
            if isinstance(coordinate, bool) or not isinstance(coordinate, (int, float)):
                raise ConfigError(f"{name}[{index}] chứa tọa độ không phải số")
            if not 0.0 <= float(coordinate) <= 1.0:
                raise ConfigError(f"{name}[{index}] có tọa độ ngoài [0.0, 1.0]")


def _validate_optional_polygon(polygon: Any, name: str) -> None:
    if polygon == []:
        return
    _validate_polygon(polygon, name)


def _positive_int(value: Any, name: str, minimum: int = 1, maximum: int | None = None) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} phải là số nguyên >= {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} phải <= {maximum}")


def _nonnegative_number(value: Any, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or value < 0:
        raise ValueError(f"{name} phải là số hữu hạn không âm")


def _finite_number(value: Any, name: str) -> float:
    """Require a finite YAML number while rejecting bool (a Python int subtype)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} phải là số hữu hạn")
    try:
        number = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} phải là số hữu hạn") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} phải là số hữu hạn")
    return number


def _validate_input_hw(
    section_data: Any,
    name: str,
    expected: tuple[int, int],
    alternatives: tuple[tuple[int, int], ...] = (),
) -> None:
    if not isinstance(section_data, dict):
        raise ValueError(f"{name.rsplit('.', 1)[0]} phải là mapping")
    input_hw = section_data.get("input_hw")
    if (
        not isinstance(input_hw, list)
        or len(input_hw) != 2
        or any(isinstance(value, bool) or not isinstance(value, int) for value in input_hw)
    ):
        raise ValueError(f"{name} phải là [H, W] nguyên")
    allowed = (expected, *alternatives)
    if tuple(input_hw) not in allowed:
        rendered = " hoặc ".join(str(list(shape)) for shape in allowed)
        raise ValueError(f"{name} phải khớp hợp đồng {rendered}")


def _validate_arch_and_model_path(
    section_data: Any,
    name: str,
    allowed_arches: set[str],
) -> None:
    if not isinstance(section_data, dict):
        raise ValueError(f"{name} phải là mapping")
    arch = section_data.get("arch", "auto")
    if arch not in allowed_arches:
        raise ValueError(f"{name}.arch phải là một trong {sorted(allowed_arches)}")
    model_path = section_data.get("model_path")
    if model_path is not None and (not isinstance(model_path, str) or not model_path.strip()):
        raise ValueError(f"{name}.model_path phải là chuỗi không rỗng hoặc null")


def _validate_yaml_config(config: dict[str, Any], rules: dict[str, Any]) -> None:
    try:
        app = config.get("app")
        if not isinstance(app, dict) or app.get("mode") not in {"traffic", "security"}:
            raise ValueError("app.mode phải là 'traffic' hoặc 'security'")

        _validate_arch_and_model_path(config.get("m1"), "m1", {"auto", "yolo", "dfine"})
        _validate_input_hw(
            config.get("m1"), "m1.input_hw", (384, 640), alternatives=((640, 640),)
        )
        roi = config.get("roi")
        if not isinstance(roi, dict):
            raise ValueError("roi phải là mapping")
        letterbox_hw = roi.get("letterbox_hw")
        if (
            not isinstance(letterbox_hw, list)
            or len(letterbox_hw) != 2
            or any(isinstance(value, bool) or not isinstance(value, int) for value in letterbox_hw)
        ):
            raise ValueError("roi.letterbox_hw phải là [H, W] nguyên")
        if tuple(letterbox_hw) != (384, 384):
            raise ValueError("roi.letterbox_hw phải khớp hợp đồng [384, 384]")
        _validate_arch_and_model_path(config.get("m3"), "m3", {"auto", "ppocr", "lprnet"})
        _validate_input_hw(
            config.get("m3"), "m3.input_hw", (48, 224), alternatives=((24, 94),)
        )
        _validate_input_hw(config.get("m4"), "m4.input_hw", (384, 640))

        runtime = config.get("runtime")
        if not isinstance(runtime, dict):
            raise ValueError("runtime phải là mapping")
        _positive_int(runtime.get("warmup_frames"), "runtime.warmup_frames", minimum=0)
        dt_min = _finite_number(runtime.get("dt_min_sec"), "runtime.dt_min_sec")
        dt_max = _finite_number(runtime.get("dt_max_sec"), "runtime.dt_max_sec")
        if not 0.0 < dt_min <= dt_max:
            raise ValueError("runtime phải thỏa 0 < dt_min_sec <= dt_max_sec")

        camera = config["camera"]
        if not isinstance(camera, dict):
            raise TypeError("camera phải là mapping")
        view_mode = camera.get("view_mode")
        if view_mode not in {"front", "rear"}:
            raise ValueError("camera.view_mode phải là 'front' hoặc 'rear'")
        _validate_polygon(camera.get("capture_polygon"), "camera.capture_polygon")
        ignore_polygons = camera.get("ignore_polygons")
        if not isinstance(ignore_polygons, list):
            raise ValueError("camera.ignore_polygons phải là danh sách đa giác")
        for index, polygon in enumerate(ignore_polygons):
            _validate_polygon(polygon, f"camera.ignore_polygons[{index}]")

        guard = config.get("guard")
        if not isinstance(guard, dict):
            raise ValueError("guard phải là mapping")
        for key in ("min_w_ratio", "min_h_ratio"):
            value = guard.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 < value <= 1.0:
                raise ValueError(f"guard.{key} phải thuộc (0, 1]")
        area_limit = guard.get("max_area_ratio")
        if isinstance(area_limit, bool) or not isinstance(area_limit, (int, float)) or not 0.0 < area_limit <= 1.0:
            raise ValueError("guard.max_area_ratio phải thuộc (0, 1]")
        aspects = guard.get("max_aspect_hw")
        if not isinstance(aspects, dict) or any(
            not isinstance(aspects.get(name), (int, float))
            or not math.isfinite(float(aspects[name]))
            or float(aspects[name]) <= 0.0
            for name in VEHICLE_CLASSES
        ):
            raise ValueError("guard.max_aspect_hw phải có ngưỡng dương cho đủ 4 lớp M1")

        tracker = config.get("tracker")
        if not isinstance(tracker, dict):
            raise ValueError("tracker phải là mapping")
        min_area_ratio = tracker.get("min_area_ratio")
        if isinstance(min_area_ratio, bool) or not isinstance(min_area_ratio, (int, float)) or not 0.0 <= min_area_ratio <= 1.0:
            raise ValueError("tracker.min_area_ratio phải thuộc [0, 1]")

        dispatcher = config.get("dispatcher")
        if not isinstance(dispatcher, dict):
            raise ValueError("dispatcher phải là mapping")
        max_plate_batch = dispatcher.get("max_plate_batch")
        if max_plate_batch is not None and max_plate_batch != "auto":
            _positive_int(max_plate_batch, "dispatcher.max_plate_batch", maximum=16)
        no_plate_classes = dispatcher.get("no_plate_classes")
        if (
            not isinstance(no_plate_classes, list)
            or len(set(no_plate_classes)) != len(no_plate_classes)
            or any(name not in VEHICLE_CLASSES for name in no_plate_classes)
        ):
            raise ValueError("dispatcher.no_plate_classes phải chứa lớp M1 hợp lệ, không trùng")
        roi_pad_ratio = dispatcher.get("roi_pad_ratio")
        if isinstance(roi_pad_ratio, bool) or not isinstance(roi_pad_ratio, (int, float)) or not 0.0 <= roi_pad_ratio < 0.5:
            raise ValueError("dispatcher.roi_pad_ratio phải thuộc [0, 0.5)")
        _positive_int(dispatcher.get("plate_miss_limit"), "dispatcher.plate_miss_limit")
        for key in ("plate_cooldown_sec",):
            _nonnegative_number(dispatcher.get(key), f"dispatcher.{key}")

        security = config.get("security")
        if not isinstance(security, dict):
            raise ValueError("security phải là mapping")
        _validate_optional_polygon(security.get("monitor_polygon"), "security.monitor_polygon")

        m4 = config.get("m4")
        if not isinstance(m4, dict):
            raise ValueError("m4 phải là mapping")
        input_hw = m4.get("input_hw")
        if (
            not isinstance(input_hw, (list, tuple))
            or len(input_hw) != 2
            or any(isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in input_hw)
        ):
            raise ValueError("m4.input_hw phải là [H, W] nguyên dương")
        if tuple(input_hw) != (384, 640):
            raise ValueError("m4.input_hw phải khớp hợp đồng security [384, 640]")
        for key in ("score_thresh", "nms_iou", "blur_pad_ratio"):
            value = m4.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"m4.{key} phải là số hữu hạn")
        if not 0.0 <= float(m4["score_thresh"]) <= 1.0 or not 0.0 <= float(m4["nms_iou"]) <= 1.0:
            raise ValueError("m4.score_thresh và m4.nms_iou phải thuộc [0, 1]")
        if float(m4["blur_pad_ratio"]) < 0.0:
            raise ValueError("m4.blur_pad_ratio phải không âm")
        _positive_int(m4.get("max_det"), "m4.max_det")
        _nonnegative_number(m4.get("face_ttl_sec"), "m4.face_ttl_sec")
        _nonnegative_number(m4.get("iou_match_thresh"), "m4.iou_match_thresh")
        if not 0.0 <= float(m4["iou_match_thresh"]) <= 1.0:
            raise ValueError("m4.iou_match_thresh phải thuộc [0, 1]")
        ema_alpha = _finite_number(m4.get("ema_alpha"), "m4.ema_alpha")
        if not 0.0 <= ema_alpha <= 1.0:
            raise ValueError("m4.ema_alpha phải thuộc [0, 1]")

        class_contracts = {
            "m1": tuple(VEHICLE_CLASSES),
            "m2": _PLATE_CLASSES,
            "m4": ("face",),
        }
        for section, expected in class_contracts.items():
            section_data = config.get(section)
            if not isinstance(section_data, dict):
                raise ValueError(f"{section} phải là mapping")
            names = section_data.get("classes")
            if not isinstance(names, list) or len(names) != len(expected):
                raise ValueError(f"{section}.classes phải có đúng {len(expected)} lớp")
            if tuple(names) != expected:
                raise ValueError(f"{section}.classes không khớp thứ tự hợp đồng {expected}")

        m3 = config.get("m3")
        if not isinstance(m3, dict):
            raise ValueError("m3 phải là mapping")
        charset = m3.get("charset")
        if charset != PLATE_CHARSET:
            raise ValueError("m3.charset phải khớp PLATE_CHARSET và đúng thứ tự giải mã CTC")

        provider = runtime.get("provider")
        if provider not in {"auto", "cuda", "cpu"}:
            raise ValueError("runtime.provider phải là auto, cuda hoặc cpu")

        voting = config.get("voting")
        if not isinstance(voting, dict):
            raise ValueError("voting phải là mapping")
        _positive_int(voting.get("min_len"), "voting.min_len")
        min_sharpness = _finite_number(voting.get("min_sharpness"), "voting.min_sharpness")
        if min_sharpness < 0.0:
            raise ValueError("voting.min_sharpness phải không âm")
        min_ocr_conf_mean = _finite_number(voting.get("min_ocr_conf_mean"), "voting.min_ocr_conf_mean")
        if not 0.0 <= min_ocr_conf_mean <= 1.0:
            raise ValueError("voting.min_ocr_conf_mean phải thuộc [0, 1]")
        _positive_int(voting.get("lock_min_votes"), "voting.lock_min_votes")
        for key in ("lock_avg_mean_thresh", "lock_avg_min_thresh"):
            value = _finite_number(voting.get(key), f"voting.{key}")
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"voting.{key} phải thuộc [0, 1]")
        if _finite_number(voting.get("lock_margin_ratio"), "voting.lock_margin_ratio") <= 0.0:
            raise ValueError("voting.lock_margin_ratio phải dương")

        privacy = config.get("privacy")
        if not isinstance(privacy, dict):
            raise ValueError("privacy phải là mapping")
        for key in ("blur_faces", "blur_plates"):
            if not isinstance(privacy.get(key), bool):
                raise ValueError(f"privacy.{key} phải là bool")
        if _finite_number(privacy.get("blur_kernel_ratio"), "privacy.blur_kernel_ratio") <= 0.0:
            raise ValueError("privacy.blur_kernel_ratio phải dương")

        for key in ("t1_regex", "t2_regex"):
            pattern = rules.get(key)
            if not isinstance(pattern, str):
                raise ValueError(f"plate_rules.{key} phải là chuỗi regex")
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"plate_rules.{key} không hợp lệ: {exc}") from exc
        if rules.get("province_check") not in {"off", "warn", "strict"}:
            raise ValueError("plate_rules.province_check phải là off, warn hoặc strict")
        codes = rules.get("province_codes")
        if not isinstance(codes, list) or any(not isinstance(code, str) for code in codes):
            raise ValueError("plate_rules.province_codes phải là danh sách mã chuỗi")
        missing_codes = sorted(_PROVINCE_CODES.difference(codes))
        if missing_codes:
            raise ValueError(f"plate_rules.province_codes thiếu mã tỉnh/thành: {', '.join(missing_codes)}")
        foreign_series = rules.get("foreign_series")
        if not isinstance(foreign_series, list) or not all(
            isinstance(code, str) and len(code) == 2 for code in foreign_series
        ):
            raise ValueError("plate_rules.foreign_series phải là danh sách")
        priors = rules.get("class_template_prior")
        allowed_templates = {"ONE_LETTER", "TWO_LETTER", "MOTO_OLD"}
        if not isinstance(priors, dict) or set(priors) != set(VEHICLE_CLASSES):
            raise ValueError("plate_rules.class_template_prior phải là mapping")
        if any(
            not isinstance(templates, list)
            or any(template not in allowed_templates for template in templates)
            for templates in priors.values()
        ):
            raise ValueError("class_template_prior chứa dạng biển không hỗ trợ")
        moto_display = rules.get("moto_old_display_classes")
        if not isinstance(moto_display, list) or any(name not in VEHICLE_CLASSES for name in moto_display):
            raise ValueError("plate_rules.moto_old_display_classes phải là danh sách")
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ConfigError(f"Cấu hình YAML không hợp lệ: {exc}") from exc


def _load_yaml_config(
    config_file: Path,
    rules_file: Path,
    cli_overrides: dict[str, Any] | None = None,
) -> AlprConfig:
    inference = _read_yaml_mapping(config_file, "config.yaml")
    plate_rules = _read_yaml_mapping(rules_file, "plate_rules.yaml")
    if cli_overrides:
        inference = _deep_merge(inference, cli_overrides)
    _validate_yaml_config(inference, plate_rules)
    sha256 = compute_config_sha256(inference, {}, plate_rules)
    return AlprConfig(
        inference=inference,
        model_contracts={},
        plate_rules=plate_rules,
        config_sha256=sha256,
        config_dir=config_file.parent,
    )


def load_config(
    config_path: Path | str = Path("configs/config.yaml"),
    rules_path: Path | str | None = None,
    *,
    cli_overrides: dict[str, Any] | None = None,
) -> AlprConfig:
    """Load, optionally override, and validate the v5.0 YAML configuration pair."""
    requested_path = Path(config_path)
    if requested_path.suffix.lower() in {".yaml", ".yml"}:
        config_file = requested_path
    else:
        config_file = requested_path / "config.yaml"

    chosen_rules = Path(rules_path) if rules_path is not None else config_file.with_name("plate_rules.yaml")
    return _load_yaml_config(config_file, chosen_rules, cli_overrides)
