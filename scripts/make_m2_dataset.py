"""Sinh sẵn dữ liệu ROI 320x320 cho M2 bằng `extract_plate_search_roi` và `roi.per_class` (§2.1, §6.3)."""

from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sinh dữ liệu train-serve đồng nhất cho M2 (§6.3).")
    parser.add_argument("--split", type=Path, required=True, help="Đường dẫn split_vN.json.")
    parser.add_argument("--config-dir", type=Path, default=Path("configs"), help="Thư mục cấu hình chứa inference.json.")
    parser.add_argument("--profile", type=str, default=None, help="Device profile ID (tùy chọn).")
    parser.add_argument("--out-dir", type=Path, required=True, help="Thư mục xuất bộ ROI 320x320.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    raise NotImplementedError(f"Chưa cài đặt make_m2_dataset cho split={args.split}")


if __name__ == "__main__":
    main()
