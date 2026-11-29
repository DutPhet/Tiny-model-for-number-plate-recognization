"""Sinh dữ liệu ảnh 48x224 đã unwrap cho M3 bằng chính `ocr_preprocess` (§3.4B, §6.3)."""

from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sinh dữ liệu train-serve đồng nhất cho M3 (§6.3).")
    parser.add_argument("--split", type=Path, required=True, help="Đường dẫn split_vN.json.")
    parser.add_argument("--config-dir", type=Path, default=Path("configs"), help="Thư mục cấu hình.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Thư mục xuất ảnh 48x224 và nhãn.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    raise NotImplementedError(f"Chưa cài đặt make_m3_dataset cho split={args.split}")


if __name__ == "__main__":
    main()
