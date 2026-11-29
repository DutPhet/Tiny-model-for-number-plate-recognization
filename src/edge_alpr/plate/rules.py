"""Luật biển số Việt Nam, kiểm tra mẫu T1/T2/FOREIGN, mã tỉnh và định dạng hiển thị (§3.4D).

Hàm ``is_valid_vn_plate`` là **hàm duy nhất** dùng ở cả ``pipeline.py`` lẫn
``PlateVoteAggregator.update()`` (§3.4D).
"""

from __future__ import annotations

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

# Bộ chữ cái hợp lệ trong biển số (loại I, J, O, Q, W — §3.4A, §3.4D)
VALID_PLATE_LETTERS = "ABCDEFGHKLMNPRSTUVXYZ"

# Các mẫu quy cách cố định (Phụ lục A.1, §3.4D)
TEMPLATE_T1_RE = re.compile(rf"^[1-9][0-9][{VALID_PLATE_LETTERS}]{{1,2}}[0-9]{{4,5}}$")
TEMPLATE_T2_RE = re.compile(rf"^[1-9][0-9](?:[{VALID_PLATE_LETTERS}]|MD)[0-9][0-9]{{4,5}}$")

# Hình dạng cho tiên nghiệm loại xe (§3.4D)
SHAPE_ONE_LETTER_RE = re.compile(rf"^\d{{2}}[{VALID_PLATE_LETTERS}]\d{{4,5}}$")
SHAPE_TWO_LETTER_RE = re.compile(rf"^\d{{2}}[{VALID_PLATE_LETTERS}]{{2}}\d{{4,5}}$")
SHAPE_MOTO_OLD_RE = TEMPLATE_T2_RE  # T2 chính là hình dạng xe máy cũ

# Ánh xạ tên hình dạng → regex (§3.4D)
_SHAPE_MAP: dict[str, re.Pattern[str]] = {
    "ONE_LETTER": SHAPE_ONE_LETTER_RE,
    "TWO_LETTER": SHAPE_TWO_LETTER_RE,
    "MOTO_OLD": SHAPE_MOTO_OLD_RE,
}

# --- Mẫu nhập nhằng 8 ký tự (§3.4D) ---
_AMBIGUOUS_8_RE = re.compile(rf"^\d{{2}}[{VALID_PLATE_LETTERS}]\d{{5}}$")
# Mẫu 9 ký tự chỉ khớp T2: ^\d{2}L\d{6}$ hoặc ^\d{2}MD\d{6}$
_T2_ONLY_9_RE = re.compile(rf"^\d{{2}}(?:[{VALID_PLATE_LETTERS}]|MD)\d{{1}}\d{{5}}$")
# Mẫu MD series
_MD_SERIES_RE = re.compile(r"^\d{2}MD\d+$")


def normalize_plate_text(raw: str) -> str:
    """Chuẩn hóa nhãn/chuỗi đọc thô: chữ hoa, ``Đ → D``, bỏ ký tự phân cách (§3.4A, §3.4D)."""
    normalized = raw.upper().replace("Đ", "D")
    return re.sub(r"[^A-Z0-9]", "", normalized)


# Alias giữ tương thích ngược
clean_plate_text = normalize_plate_text


def build_foreign_plate_regex(unsupported_series: list[str]) -> re.Pattern[str]:
    """Dựng mẫu FOREIGN từ ``plate_rules.unsupported_series`` (§3.4D).

    Chấp nhận cả hai thứ tự: ``80441NG02`` (pháp lý) và ``80NG44102`` (sê-ri liền sau mã tỉnh).
    """
    escaped = "|".join(re.escape(s.upper()) for s in unsupported_series)
    return re.compile(rf"^[1-9][0-9](?:[0-9]{{3}}(?:{escaped})[0-9]{{2}}|(?:{escaped})[0-9]{{5}})$")


def is_unsupported_foreign_plate(clean: str, plate_rules: dict[str, Any]) -> bool:
    """Kiểm tra biển ngoại giao/nước ngoài (``NG``, ``NN``, ``CV``, ...) ở cả hai thứ tự (§3.4D)."""
    series = plate_rules.get("unsupported_series", ["NG", "NN", "CV"])
    if not series:
        return False
    return bool(build_foreign_plate_regex(series).match(clean))


def _check_province(
    clean: str,
    province_check: str,
    province_codes: list[str],
) -> str | None:
    """Kiểm tra mã tỉnh 2 chữ số đầu (§3.4D).

    Returns ``None`` nếu hợp lệ, ``"province_unknown"`` nếu mã không tồn tại.
    """
    if province_check == "off":
        return None
    code = clean[:2]
    if code not in province_codes:
        if province_check == "strict":
            return "province_unknown"
        # warn: log nhưng vẫn chấp nhận
        logger.debug("province_check=warn: mã tỉnh %s không có trong danh sách", code)
        return "province_unknown"
    return None


def is_valid_vn_plate(
    clean: str,
    plate_rules: dict[str, Any] | None = None,
) -> bool:
    """Hàm duy nhất kiểm tra chuỗi ``clean`` hợp chuẩn biển số VN (§3.4D).

    Chỉ trả ``True``/``False``. Dùng ``validate_vn_plate`` để có ``rejected_reason`` chi tiết.
    """
    reason = validate_vn_plate(clean, plate_rules)
    return reason is None


def validate_vn_plate(
    clean: str,
    plate_rules: dict[str, Any] | None = None,
) -> str | None:
    """Kiểm tra chuỗi ``clean`` và trả ``rejected_reason`` hoặc ``None`` nếu hợp lệ (§3.4D).

    Thứ tự: FOREIGN → T1/T2 → province_check.
    """
    if plate_rules is None:
        plate_rules = {}

    # 1. Kiểm tra unsupported_format TRƯỚC T1/T2 (§3.4D bắt buộc)
    if is_unsupported_foreign_plate(clean, plate_rules):
        return "unsupported_format"

    # 2. Kiểm tra T1/T2
    enabled = set(plate_rules.get("enabled_templates", ["T1", "T2"]))
    matched = False
    if "T1" in enabled and TEMPLATE_T1_RE.match(clean):
        matched = True
    if "T2" in enabled and TEMPLATE_T2_RE.match(clean):
        matched = True
    if not matched:
        return "no_template"

    # 3. Kiểm tra mã tỉnh
    province_check = str(plate_rules.get("province_check", "warn"))
    province_codes = list(plate_rules.get("province_codes", []))
    if province_check != "off" and province_codes:
        prov_result = _check_province(clean, province_check, province_codes)
        if prov_result is not None and province_check == "strict":
            return prov_result
        # warn: ghi nhận nhưng không từ chối (trả None → hợp lệ), log ở _check_province

    return None


def compute_prior_mult(
    clean: str,
    vehicle_class: str,
    plate_rules: dict[str, Any],
    prior_mismatch_mult: float = 0.5,
) -> float:
    """Tính hệ số tiên nghiệm mềm theo loại xe ổn định (§3.4D).

    Trả ``1.0`` nếu khớp, ``prior_mismatch_mult`` (mặc định 0.5) nếu không.
    """
    class_prior = plate_rules.get("class_template_prior", {})
    allowed_shapes = class_prior.get(vehicle_class)
    if allowed_shapes is None:
        # Không có cấu hình cho lớp → không phạt
        return 1.0

    for shape_name in allowed_shapes:
        pattern = _SHAPE_MAP.get(shape_name)
        if pattern is not None and pattern.match(clean):
            return 1.0

    return float(prior_mismatch_mult)


def format_plate_display(
    plate_text: str,
    vehicle_class: str,
    plate_rules: dict[str, Any] | None = None,
) -> str:
    """Định dạng chuỗi hiển thị thuần túy (§3.4D).

    Hàm thuần ``(plate_text, vehicle_class)`` → chuỗi hiển thị, tính lại mỗi khung.

    Quy tắc:
    - Series ``MD`` luôn hiển thị theo T2 bất kể loại xe (§3.4D).
    - Chuỗi nhập nhằng 8 ký tự ``^\\d{2}L\\d{5}$``:
      * ``vehicle_class ∈ moto_old_display_classes`` → T2: ``29-B1 1234``
      * Ngược lại → T1: ``29B-112.34``
    - Chuỗi 9 ký tự ``^\\d{2}L\\d{6}$`` luôn T2 (§3.4D).
    - Xe máy cấp mới (2 chữ cái, vehicle_class == "motorcycle"): ``29-AB 123.45``
    """
    if plate_rules is None:
        plate_rules = {}

    clean = plate_text
    moto_old_classes = plate_rules.get("moto_old_display_classes", ["motorcycle"])

    # Kiểm tra MD series → luôn T2 bất kể loại xe (§3.4D)
    if _MD_SERIES_RE.match(clean):
        return _format_moto_old(clean)

    # Kiểm tra hai chữ cái series + motorcycle → xe máy cấp mới (§3.4D)
    if SHAPE_TWO_LETTER_RE.match(clean) and vehicle_class == "motorcycle":
        # Trừ trường hợp đã xử lý MD ở trên
        return _format_moto_new_2letter(clean)

    # Chuỗi nhập nhằng 8 ký tự ^\\d{2}L\\d{5}$
    if _AMBIGUOUS_8_RE.match(clean):
        if vehicle_class in moto_old_classes:
            return _format_moto_old(clean)
        else:
            return _format_car(clean)

    # T2 rõ ràng (9 ký tự dạng \\d{2}L\\d{6}, hoặc T2 không nhập nhằng)
    if TEMPLATE_T2_RE.match(clean) and not TEMPLATE_T1_RE.match(clean):
        return _format_moto_old(clean)
    if TEMPLATE_T2_RE.match(clean) and len(clean) == 9:
        # 9 ký tự chỉ khớp T2 nên luôn hiển thị theo xe máy cũ
        return _format_moto_old(clean)

    # T1 (ô tô / series 2 chữ)
    if TEMPLATE_T1_RE.match(clean):
        if SHAPE_TWO_LETTER_RE.match(clean):
            return _format_car_2letter(clean)
        return _format_car(clean)

    # Fallback
    return clean


def _format_car(clean: str) -> str:
    """Ô tô 1 chữ cái: ``30K-123.45`` (5 số) hoặc ``51F-1234`` (4 số)."""
    # province(2) + letter(1) + digits
    prefix = clean[:3]  # "30K"
    digits = clean[3:]
    if len(digits) == 5:
        return f"{prefix}-{digits[:3]}.{digits[3:]}"
    elif len(digits) == 4:
        return f"{prefix}-{digits}"
    return f"{prefix}-{digits}"


def _format_car_2letter(clean: str) -> str:
    """Ô tô 2 chữ cái: ``30LD-123.45`` (5 số) hoặc ``30LD-1234`` (4 số)."""
    prefix = clean[:4]  # "30LD"
    digits = clean[4:]
    if len(digits) == 5:
        return f"{prefix}-{digits[:3]}.{digits[3:]}"
    elif len(digits) == 4:
        return f"{prefix}-{digits}"
    return f"{prefix}-{digits}"


def _format_moto_old(clean: str) -> str:
    """Xe máy cũ: ``29-B1 123.45`` (5 số phần đuôi) hoặc ``29-B1 1234`` (4 số phần đuôi).

    Cấu trúc: province(2) + series(1 chữ hoặc MD) + 1 số + digits
    """
    province = clean[:2]
    # Xác định series: MD hoặc 1 chữ cái
    if clean[2:4] == "MD":
        series = "MD"
        rest = clean[4:]  # 1 số + digits
    else:
        series = clean[2]
        rest = clean[3:]  # 1 số + digits
    # rest = "1" + "12345" hoặc "1" + "1234"
    if len(rest) >= 1:
        series_digit = rest[0]
        tail = rest[1:]
    else:
        return clean

    if len(tail) == 5:
        return f"{province}-{series}{series_digit} {tail[:3]}.{tail[3:]}"
    elif len(tail) == 4:
        return f"{province}-{series}{series_digit} {tail}"
    return f"{province}-{series}{series_digit} {tail}"


def _format_moto_new_2letter(clean: str) -> str:
    """Xe máy cấp mới 2 chữ cái: ``29-AB 123.45`` (5 số) hoặc ``29-AB 1234`` (4 số)."""
    province = clean[:2]
    letters = clean[2:4]
    digits = clean[4:]
    if len(digits) == 5:
        return f"{province}-{letters} {digits[:3]}.{digits[3:]}"
    elif len(digits) == 4:
        return f"{province}-{letters} {digits}"
    return f"{province}-{letters} {digits}"
