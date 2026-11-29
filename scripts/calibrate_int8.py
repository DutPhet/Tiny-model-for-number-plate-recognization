"""Hiệu chuẩn và kiểm tra cổng chấp nhận INT8 trên tập train hiệu chuẩn và val (§8.3)."""

from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Hiệu chuẩn INT8 và kiểm tra cổng §8.3.")
    parser.add_argument("--split", type=Path, required=True, help="split_vN.json (hiệu chuẩn chỉ từ train, kiểm tra cổng trên val).")
    parser.add_argument("--models-dir", type=Path, default=Path("weights"))
    parser.add_argument("--device-id", type=str, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    raise NotImplementedError(f"Chưa cài đặt calibrate_int8 cho device_id={args.device_id}")


if __name__ == "__main__":
    main()
