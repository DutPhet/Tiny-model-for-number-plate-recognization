"""Huấn luyện M1 (YOLO11n, 6 lớp phương tiện) theo `configs/training/m1_vehicle.yaml` (§6.4)."""

from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Huấn luyện M1 YOLO11n (§6.4).")
    parser.add_argument("--cfg", type=Path, default=Path("configs/training/m1_vehicle.yaml"))
    parser.add_argument("--data", type=Path, required=True, help="Tệp YAML dữ liệu Ultralytics.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    raise NotImplementedError(f"Chưa cài đặt train_m1 với cfg={args.cfg}")


if __name__ == "__main__":
    main()
