"""Luật biển số Việt Nam, kiểm tra mẫu T1/T2/FOREIGN, mã tỉnh và định dạng hiển thị (§3.4D)."""

from __future__ import annotations

import re
from typing import Any

# Bộ chữ cái hợp lệ trong biển số (loại I, J, O, Q, W — §3.4A, §3.4D)
VALID_PLATE_LETTERS = "ABCDEFGHKLMNPRSTUVXYZ"

# Các mẫu quy cách cố định (Phụ lục A.1, §3.4D)
TEMPLATE_T1_RE = re.compile(rf"^[1-9][0-9][{VALID_PLATE_LETTERS}]{{1,2}}[0-9]{{4,5}}$")
TEMPLATE_T2_RE = re.compile(rf"^[1-9][0-9](?:[{VALID_PLATE_LETTERS}]|MD)[0-9][0-9]{{4,5}}$")

SHAPE_ONE_LETTER_RE = re.compile(rf"^[0-9]{{2}}[{VALID_PLATE_LETTERS}][0-9]{{4,5}}$")
SHAPE_TWO_LETTER_RE = re.compile(rf"^[0-9]{{2}}[{VALID_PLATE_LETTERS}]{{2}}[0-9]{{4,5}}$")


def clean_plate_text(raw: str) -> str:
    """Chuẩn hóa nhãn/chuỗi đọc thô: chữ hoa, `Đ -> D`, bỏ ký tự phân cách (§3.4A, §3.4D)."""
    normalized = raw.upper().replace("Đ", "D")
    return re.sub(r"[^A-Z0-9]", "", normalized)


def build_foreign_plate_regex(unsupported_series: list[str]) -> re.Pattern[str]:
    """Dựng mẫu FOREIGN từ `plate_rules.unsupported_series` (§3.4D)."""
    escaped = "|".join(re.escape(s.upper()) for s in unsupported_series)
    return re.compile(rf"^[1-9][0-9](?:[0-9]{{3}}(?:{escaped})[0-9]{{2}}|(?:{escaped})[0-9]{{5}})$")


def is_unsupported_foreign_plate(clean: str, plate_rules: dict[str, Any]) -> bool:
    """Kiểm tra biển ngoại giao/nước ngoài (`NG`, `NN`, `CV`, ...) ở cả hai thứ tự đọc (§3.4D)."""
    series = plate_rules.get("unsupported_series", ["NG", "NN", "CV"])
    if not series:
        return False
    return bool(build_foreign_plate_regex(series).match(clean))


def is_valid_vn_plate(clean: str, plate_rules: dict[str, Any] | None = None) -> bool:
    """Hàm duy nhất kiểm tra chuỗi `clean` hợp chuẩn biển số Việt Nam (§3.4D)."""
    raise NotImplementedError("Cài đặt kiểm tra T1/T2, chặn FOREIGN và kiểm tra mã tỉnh theo §3.4D")


def format_plate_display(
    plate_text: str,
    vehicle_class: str,
    plate_rules: dict[str, Any] | None = None,
) -> str:
    """Định dạng chuỗi hiển thị thuần túy từ `(plate_text, loại xe ổn định hiện tại)` (§3.4D)."""
    raise NotImplementedError("Cài đặt format_plate_display (gồm luật chuỗi nhập nhằng và MD) theo §3.4D")
