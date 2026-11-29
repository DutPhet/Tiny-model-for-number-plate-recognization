"""Xuất M3 (PaddleOCR CTC) sang ONNX qua Paddle2ONNX + sidecar .meta.json (§2.2, §8.1)."""

from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Xuất M3 PP-OCRv5 sang ONNX (ctc_probs_NTC) + .meta.json (§8.1).")
    parser.add_argument("--infer-dir", type=Path, required=True, help="Thư mục mô hình suy luận PaddleOCR đã export.")
    parser.add_argument("--out", type=Path, default=Path("weights/plate_rec_ppocrv5.onnx"))
    parser.add_argument("--val-crops", type=Path, default=None, help="Tập crop val kiểm tra tương đương (>= 2,000 crop).")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    raise NotImplementedError(f"Chưa cài đặt export_ppocr từ {args.infer_dir}")


if __name__ == "__main__":
    main()
