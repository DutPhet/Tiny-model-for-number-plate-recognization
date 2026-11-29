"""Đánh giá đầy đủ M1, M2, M3, Tracking, E2E và chạy ablation trên `val`/`test` (§7.1, §7.3)."""

from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Đánh giá hệ thống Edge ALPR theo §7.1 và §7.3.")
    parser.add_argument("--split", type=Path, required=True, help="Đường dẫn split_vN.json.")
    parser.add_argument("--subset", choices=["val", "test"], default="val")
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    parser.add_argument("--tier", choices=["A", "B", "C"], default=None)
    parser.add_argument("--profile", type=str, default=None)
    parser.add_argument("--out", type=Path, default=Path("reports/eval_report.json"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    raise NotImplementedError(f"Chưa cài đặt evaluate cho subset={args.subset}")


if __name__ == "__main__":
    main()
