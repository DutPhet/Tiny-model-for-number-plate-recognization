"""Biên dịch engine TensorRT/RKNN theo thiết bị từ ONNX đã kiểm tra checksum (§2.2, §8.2)."""

from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Dựng engine TensorRT/RKNN vào weights/engines/<device_id>/ (§8.2).")
    parser.add_argument("--models-dir", type=Path, default=Path("weights"))
    parser.add_argument("--device-id", type=str, required=True)
    parser.add_argument("--backend", choices=["trt", "rknn"], required=True)
    parser.add_argument("--precision", choices=["fp16", "int8"], default="fp16")
    parser.add_argument("--max-batch-k", type=int, default=2, help="Hồ sơ batch tối đa K cho M2/M3.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    raise NotImplementedError(f"Chưa cài đặt build_engine cho device_id={args.device_id}")


if __name__ == "__main__":
    main()
