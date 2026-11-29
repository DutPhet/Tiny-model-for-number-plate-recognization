"""Giao diện dòng lệnh `edge-alpr` và mã thoát chuẩn `0/2/3/4/5` (§4.2)."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Sequence

from edge_alpr.config import ConfigError, load_config
from edge_alpr.contracts import ContractMismatchError
from edge_alpr.types import (
    EXIT_BAD_ARGS,
    EXIT_CONFIG_OR_CONTRACT_ERROR,
    EXIT_RUNTIME_INFERENCE_ERROR,
    EXIT_SOURCE_ERROR,
    EXIT_SUCCESS,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="edge-alpr",
        description="Hệ thống Nhận diện & Phân loại Phương tiện, Đọc Biển số Thời gian thực ở Biên (v3.0).",
    )
    # Nguồn (§4.2)
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Ảnh (.jpg/.png), video (.mp4/.avi), chỉ số webcam, URL rtsp:///http(s):// hoặc chuỗi GStreamer.",
    )
    # Mô hình (§4.2)
    parser.add_argument("--models-dir", type=Path, default=Path("weights"), help="Thư mục chứa ONNX và MANIFEST.sha256.")
    parser.add_argument("--backend", choices=["auto", "trt", "rknn", "onnx"], default=None, help="Backend suy luận.")
    parser.add_argument("--precision", choices=["fp16", "int8", "fp32"], default=None, help="Độ chính xác suy luận.")
    # Cấu hình (§4.2)
    parser.add_argument("--config-dir", type=Path, default=Path("configs"), help="Thư mục cấu hình.")
    parser.add_argument("--tier", choices=["A", "B", "C"], default=None, help="Ghi đè theo hạng thiết bị.")
    parser.add_argument("--profile", type=str, default=None, help="Ghi đè theo device_id trong configs/profiles/.")
    # Đầu ra (§4.2)
    parser.add_argument("--output-dir", type=Path, default=Path("reports"), help="Thư mục lưu media đầu ra.")
    parser.add_argument("--output-json", type=Path, default=None, help="Đường dẫn xuất JSON Lines (FrameAlprResult).")
    parser.add_argument("--no-video", action="store_true", help="Không ghi video đầu ra.")
    # Hiển thị / gỡ lỗi (§4.2)
    parser.add_argument("--show", action="store_true", help="Hiển thị cửa sổ xem trực tiếp.")
    parser.add_argument("--max-frames", type=int, default=None, help="Giới hạn số khung xử lý.")
    parser.add_argument("--debug-draw-all", action="store_true", help="Vẽ cả các track chưa qua cổng hiển thị.")
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Mức ghi log (mặc định INFO; đường nóng chỉ ghi ở DEBUG).",
    )
    # Hiệu năng (§4.2, §8.5)
    parser.add_argument("--bench", action="store_true", help="Chạy đo hiệu năng p50/p95/p99, FPS và bộ nhớ (§8.5).")
    # Quyền riêng tư (§4.2, §9.1)
    parser.add_argument("--blur-plates", action="store_true", help="Làm mờ vùng biển số trên media lưu.")
    parser.add_argument("--no-plate-log", action="store_true", help="Lược bỏ chuỗi biển khỏi JSON Lines.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return EXIT_SUCCESS if exc.code == 0 else EXIT_BAD_ARGS

    logging.basicConfig(level=getattr(logging, args.log_level))

    cli_overrides: dict[str, dict[str, str]] = {}
    runtime_overrides: dict[str, str] = {}
    if args.backend is not None:
        runtime_overrides["backend"] = args.backend
    if args.precision is not None:
        runtime_overrides["precision"] = args.precision
    if runtime_overrides:
        cli_overrides["runtime"] = runtime_overrides

    try:
        _cfg = load_config(
            config_dir=args.config_dir,
            tier=args.tier,
            profile=args.profile,
            cli_overrides=cli_overrides or None,
        )
    except (ConfigError, ContractMismatchError) as exc:
        logging.error("Lỗi cấu hình/hợp đồng: %s", exc)
        return EXIT_CONFIG_OR_CONTRACT_ERROR

    try:
        from edge_alpr.runtime.pipeline import run_cli_pipeline

        return run_cli_pipeline(args=args, config=_cfg)
    except FileNotFoundError as exc:
        logging.error("Không mở được nguồn: %s", exc)
        return EXIT_SOURCE_ERROR
    except NotImplementedError as exc:
        logging.error("Pipeline chưa cài đặt đầy đủ: %s", exc)
        return EXIT_RUNTIME_INFERENCE_ERROR
    except Exception as exc:  # pragma: no cover - phòng hộ lỗi runtime
        logging.exception("Lỗi suy luận khi chạy: %s", exc)
        return EXIT_RUNTIME_INFERENCE_ERROR


if __name__ == "__main__":
    sys.exit(main())
