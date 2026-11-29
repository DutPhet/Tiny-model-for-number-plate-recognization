"""Huấn luyện M2 (YOLO11n, 2 lớp layout biển số) theo `configs/training/m2_plate.yaml` (§6.4)."""

from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Huấn luyện M2 YOLO11n (§6.4).")
    parser.add_argument("--cfg", type=Path, default=Path("configs/training/m2_plate.yaml"))
    parser.add_argument("--data", type=Path, required=True, help="Tệp YAML dữ liệu ROI 320x320.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    raise NotImplementedError(f"Chưa cài đặt train_m2 với cfg={args.cfg}")


if __name__ == "__main__":
    main()
