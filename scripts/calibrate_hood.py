"""Hiệu chuẩn `m1.hood_cutoff_ratio` trên >= 300 khung cho `configs/profiles/<device_id>.json` (§3.1C)."""

from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Hiệu chuẩn đường cắt đáy nắp capo/taplo (§3.1C).")
    parser.add_argument("--video", type=Path, required=True, help="Video dashcam di chuyển (>= 300 khung).")
    parser.add_argument("--device-id", type=str, required=True, help="Định danh thiết bị cho profile.")
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    raise NotImplementedError(f"Chưa cài đặt calibrate_hood cho device_id={args.device_id}")


if __name__ == "__main__":
    main()
