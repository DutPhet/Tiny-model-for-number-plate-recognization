"""Xuất M1 (640x384, batch=1) / M2 (320x320, batch động 1..K) sang ONNX FP32 + sidecar .meta.json (§2.2, §8.1)."""

from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Xuất YOLO11n M1/M2 sang ONNX và sinh sidecar .meta.json (§8.1).")
    parser.add_argument("--module", choices=["m1_vehicle", "m2_plate"], required=True)
    parser.add_argument("--weights", type=Path, required=True, help="Đường dẫn .pt sau huấn luyện.")
    parser.add_argument("--out", type=Path, required=True, help="Đường dẫn xuất .onnx trong weights/.")
    parser.add_argument("--val-images", type=Path, default=None, help="Thư mục ảnh val kiểm tra tương đương (>= 200 ảnh).")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    raise NotImplementedError(f"Chưa cài đặt export_yolo cho module={args.module}")


if __name__ == "__main__":
    main()
