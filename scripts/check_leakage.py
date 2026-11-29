"""Kiểm tra rò rỉ dữ liệu giữa train/val/test bằng SHA-256, pHash/dHash và chuỗi biển (§6.5)."""

from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Kiểm tra rò rỉ dữ liệu (§6.5).")
    parser.add_argument("--split", type=Path, required=True, help="Đường dẫn split_vN.json.")
    parser.add_argument("--max-hamming", type=int, default=6, help="Ngưỡng khoảng cách Hamming pHash/dHash.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    raise NotImplementedError(f"Chưa cài đặt check_leakage cho split={args.split}")


if __name__ == "__main__":
    main()
