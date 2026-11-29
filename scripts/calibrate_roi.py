"""Hiệu chuẩn `roi.per_class` (`top_trim_ratio`, `pad_ratio`) trên cặp (xe, biển) GT tập `train` (§3.2D)."""

from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Hiệu chuẩn ROI theo lớp xe (§3.2D).")
    parser.add_argument("--split", type=Path, required=True, help="Đường dẫn split_vN.json (chỉ dùng train).")
    parser.add_argument("--device-id", type=str, default=None, help="Ghi vào profile hoặc cập nhật inference.json.")
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    raise NotImplementedError(f"Chưa cài đặt calibrate_roi cho split={args.split}")


if __name__ == "__main__":
    main()
