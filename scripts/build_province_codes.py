"""Dựng `province_codes` hợp của Thông tư 51/2025/TT-BCA và các mã cũ còn lưu hành (§0.2, §3.4D).

Có thể xuất ra stdout / tệp riêng hoặc cập nhật trực tiếp trường `province_codes`
trong `configs/plate_rules.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jsonschema

# Bảng mã ký hiệu biển số theo 34 tỉnh/thành (Thông tư 51/2025/TT-BCA, hiệu lực 01/07/2025)
# hợp cùng các mã tỉnh/thành cũ vẫn còn lưu hành và mã cơ quan Trung ương (80).
TT51_2025_AND_CIRCULATING_CODES: dict[str, tuple[str, ...]] = {
    "Tuyên Quang (hợp Tuyên Quang + Hà Giang)": ("22", "23"),
    "Cao Bằng": ("11",),
    "Lai Châu": ("25",),
    "Lào Cai (hợp Lào Cai + Yên Bái)": ("21", "24"),
    "Thái Nguyên (hợp Thái Nguyên + Bắc Kạn)": ("20", "97"),
    "Điện Biên": ("27",),
    "Lạng Sơn": ("12",),
    "Sơn La": ("26",),
    "Phú Thọ (hợp Phú Thọ + Vĩnh Phúc + Hòa Bình)": ("19", "28", "88"),
    "Bắc Ninh (hợp Bắc Ninh + Bắc Giang)": ("98", "99"),
    "Quảng Ninh": ("14",),
    "TP. Hà Nội": ("29", "30", "31", "32", "33", "40"),
    "TP. Hải Phòng (hợp Hải Phòng + Hải Dương)": ("15", "16", "34"),
    "Hưng Yên (hợp Hưng Yên + Thái Bình)": ("17", "89"),
    "Ninh Bình (hợp Ninh Bình + Hà Nam + Nam Định)": ("18", "35", "90"),
    "Thanh Hóa": ("36",),
    "Nghệ An": ("37",),
    "Hà Tĩnh": ("38",),
    "Quảng Trị (hợp Quảng Trị + Quảng Bình)": ("73", "74"),
    "TP. Huế": ("75",),
    "TP. Đà Nẵng (hợp Đà Nẵng + Quảng Nam)": ("43", "92"),
    "Quảng Ngãi (hợp Quảng Ngãi + Kon Tum)": ("76", "82"),
    "Gia Lai (hợp Gia Lai + Bình Định)": ("77", "81"),
    "Đắk Lắk (hợp Đắk Lắk + Phú Yên)": ("47", "78"),
    "Khánh Hòa (hợp Khánh Hòa + Ninh Thuận)": ("79", "85"),
    "Lâm Đồng (hợp Lâm Đồng + Đắk Nông + Bình Thuận)": ("48", "49", "86"),
    "Đồng Nai (hợp Đồng Nai + Bình Phước)": ("39", "60", "93"),
    "TP. Hồ Chí Minh (hợp TP.HCM + Bình Dương + Bà Rịa-Vũng Tàu)": (
        "41",
        "50",
        "51",
        "52",
        "53",
        "54",
        "55",
        "56",
        "57",
        "58",
        "59",
        "61",
        "72",
    ),
    "Tây Ninh (hợp Tây Ninh + Long An)": ("62", "70"),
    "Đồng Tháp (hợp Đồng Tháp + Tiền Giang)": ("63", "66"),
    "Vĩnh Long (hợp Vĩnh Long + Bến Tre + Trà Vinh)": ("64", "71", "84"),
    "An Giang (hợp An Giang + Kiên Giang)": ("67", "68"),
    "TP. Cần Thơ (hợp Cần Thơ + Hậu Giang + Sóc Trăng)": ("65", "83", "95"),
    "Cà Mau (hợp Cà Mau + Bạc Liêu)": ("69", "94"),
    "Cục Cảnh sát giao thông (cơ quan Trung ương)": ("80",),
}

# Mã lịch sử trước 1997 (Hà Bắc cũ, hiện thuộc kho dự trữ)
HISTORICAL_PRE_1997_CODES: tuple[str, ...] = ("13",)


def build_province_codes(*, include_historical_13: bool = False) -> list[str]:
    """Trả danh sách mã tỉnh 2 chữ số đã sắp xếp tăng dần, không trùng lặp (§3.4D)."""
    codes: set[str] = set()
    for group_codes in TT51_2025_AND_CIRCULATING_CODES.values():
        codes.update(group_codes)
    if include_historical_13:
        codes.update(HISTORICAL_PRE_1997_CODES)
    return sorted(codes)


def update_plate_rules_file(
    plate_rules_path: Path,
    codes: list[str],
    schema_path: Path | None = None,
) -> dict[str, object]:
    """Cập nhật trường `province_codes` trong `configs/plate_rules.json` và kiểm tra schema."""
    data = json.loads(plate_rules_path.read_text(encoding="utf-8"))
    data["province_codes"] = codes
    if schema_path is not None and schema_path.is_file():
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        jsonschema.validate(instance=data, schema=schema)
    plate_rules_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return data


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sinh danh sách mã tỉnh hợp của Thông tư 51/2025/TT-BCA và mã cũ lưu hành (§3.4D)."
    )
    parser.add_argument(
        "--plate-rules",
        type=Path,
        default=Path("configs/plate_rules.json"),
        help="Đường dẫn configs/plate_rules.json để cập nhật trường province_codes.",
    )
    parser.add_argument(
        "--schema",
        type=Path,
        default=Path("configs/schemas/plate_rules.schema.json"),
        help="Đường dẫn JSON Schema kiểm định plate_rules.json.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Nếu chỉ định, xuất danh sách mã tỉnh ra tệp JSON riêng thay vì chỉ cập nhật plate_rules.json.",
    )
    parser.add_argument(
        "--include-historical-13",
        action="store_true",
        help="Bao gồm cả mã lịch sử 13 (Hà Bắc cũ trước 1997).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Chỉ in danh sách mã tỉnh ra stdout, không ghi tệp.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    codes = build_province_codes(include_historical_13=args.include_historical_13)

    if args.dry_run:
        print(json.dumps({"count": len(codes), "province_codes": codes}, indent=2, ensure_ascii=False))
        return

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(codes, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Đã xuất {len(codes)} mã tỉnh ra {args.out}")

    if args.plate_rules is not None and (args.out is None or args.plate_rules.exists()):
        update_plate_rules_file(args.plate_rules, codes, schema_path=args.schema)
        print(f"Đã cập nhật {len(codes)} mã tỉnh vào {args.plate_rules}")


if __name__ == "__main__":
    main()
