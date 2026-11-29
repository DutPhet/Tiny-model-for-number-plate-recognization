"""Chia tập train/val/test (70/15/15) theo `group_id` có phân tầng (§6.5).

Đóng băng kết quả thành `data/splits/split_vN.json` kèm SHA-256 để tham chiếu
trong `train_meta.dataset_manifest_sha256`.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chia dữ liệu theo group_id có phân tầng (§6.5).")
    parser.add_argument("--manifest", type=Path, required=True, help="Đường dẫn tệp manifest nguồn.")
    parser.add_argument("--out", type=Path, required=True, help="Đường dẫn xuất data/splits/split_vN.json.")
    parser.add_argument("--seed", type=int, default=0, help="Seed cố định.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    raise NotImplementedError(f"Chưa cài đặt make_splits cho manifest={args.manifest} -> {args.out}")


if __name__ == "__main__":
    main()
