"""Hiệu chuẩn `ocr_voting.min_sharpness = P_20` trên crop đọc đúng ở tập `val` (§3.4E)."""

from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Hiệu chuẩn ngưỡng độ nét min_sharpness (§3.4E).")
    parser.add_argument("--split", type=Path, required=True, help="Đường dẫn split_vN.json (chỉ dùng val).")
    parser.add_argument("--device-id", type=str, required=True, help="Định danh thiết bị.")
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    raise NotImplementedError(f"Chưa cài đặt calibrate_sharpness cho device_id={args.device_id}")


if __name__ == "__main__":
    main()
