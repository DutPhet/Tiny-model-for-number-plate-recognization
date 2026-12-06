"""v5.0 Edge ALPR command line interface and standard exit codes."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from edge_alpr.config import ConfigError, load_config
from edge_alpr.exceptions import ContractMismatchError
from edge_alpr.types import (
    EXIT_BAD_ARGS,
    EXIT_CONFIG_OR_CONTRACT_ERROR,
    EXIT_RUNTIME_INFERENCE_ERROR,
    EXIT_SOURCE_ERROR,
    EXIT_SUCCESS,
)

logger = logging.getLogger(__name__)


def _batch_arg(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("batch phải là số nguyên trong [1, 16]") from exc
    if not 1 <= parsed <= 16:
        raise argparse.ArgumentTypeError("batch phải thuộc [1, 16]")
    return parsed


def _positive_arg(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("giá trị phải là số nguyên dương") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("giá trị phải là số nguyên dương")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="edge-alpr", description="Edge ALPR realtime v5.0")
    parser.add_argument("--source", required=True, help="Ảnh, video, webcam index hoặc RTSP URL")
    parser.add_argument("--mode", choices=("traffic", "security"))
    parser.add_argument("--config", type=Path, default=Path("configs/config.yaml"))
    parser.add_argument("--rules", type=Path, default=Path("configs/plate_rules.yaml"))
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"))
    parser.add_argument("--m1-model", type=Path, help="Ghi đè ONNX model M1")
    parser.add_argument("--m3-model", type=Path, help="Ghi đè ONNX model M3")
    parser.add_argument("--view-mode", choices=("front", "rear"))
    parser.add_argument("--max-plate-batch", type=_batch_arg)
    parser.add_argument("--output", type=Path, help="Đường dẫn ảnh/video annotation")
    parser.add_argument("--json-out", type=Path, help="Đường dẫn JSON Lines")
    show_group = parser.add_mutually_exclusive_group()
    show_group.add_argument("--show", dest="show", action="store_true")
    show_group.add_argument("--no-show", dest="show", action="store_false")
    parser.set_defaults(show=False)
    face_group = parser.add_mutually_exclusive_group()
    face_group.add_argument("--blur-faces", dest="blur_faces", action="store_true")
    face_group.add_argument("--no-blur-faces", dest="blur_faces", action="store_false")
    parser.set_defaults(blur_faces=None)
    plate_group = parser.add_mutually_exclusive_group()
    plate_group.add_argument("--blur-plates", dest="blur_plates", action="store_true")
    plate_group.add_argument("--no-blur-plates", dest="blur_plates", action="store_false")
    parser.set_defaults(blur_plates=None)
    parser.add_argument("--max-frames", type=_positive_arg)
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    return parser


def _jsonable(value: Any) -> Any:
    from dataclasses import fields, is_dataclass
    import numpy as np

    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if is_dataclass(value):
        return {field.name: _jsonable(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    return value


def _main_v5(argv: Sequence[str]) -> int:
    """Run the v5 traffic or security pipeline on an image, video, or stream."""
    import cv2
    import numpy as np
    from copy import deepcopy
    from edge_alpr.pipeline import create_pipeline
    from edge_alpr.visualize import draw_frame_annotations

    parser = build_parser()
    try:
        args = parser.parse_args(list(argv))
    except SystemExit as exc:
        return EXIT_SUCCESS if exc.code == 0 else EXIT_BAD_ARGS
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    try:
        loaded = load_config(config_path=args.config, rules_path=args.rules)
        cfg = deepcopy(loaded.inference)
        cfg.setdefault("app", {})["mode"] = args.mode or cfg.get("app", {}).get("mode", "traffic")
        cfg.setdefault("camera", {})
        cfg.setdefault("privacy", {})
        cfg.setdefault("dispatcher", {})
        if args.view_mode is not None:
            cfg["camera"]["view_mode"] = args.view_mode
        if args.max_plate_batch is not None:
            cfg["dispatcher"]["max_plate_batch"] = args.max_plate_batch
        if args.blur_faces is not None:
            cfg["privacy"]["blur_faces"] = args.blur_faces
        if args.blur_plates is not None:
            cfg["privacy"]["blur_plates"] = args.blur_plates
    except (ConfigError, ContractMismatchError, FileNotFoundError, ValueError) as exc:
        logger.error("Lỗi cấu hình/hợp đồng: %s", exc)
        return EXIT_CONFIG_OR_CONTRACT_ERROR

    source_text = str(args.source)
    source_path = Path(source_text)
    image_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    live = source_text.isdigit() or source_text.lower().startswith(
        ("rtsp://", "rtmp://", "http://", "https://")
    )
    still = source_path.suffix.lower() in image_suffixes and not live
    capture = writer = json_file = pipeline = None
    show = bool(args.show)
    frame_index = 0
    fps_source = 30.0
    try:
        if still:
            first_frame = cv2.imread(source_text, cv2.IMREAD_COLOR)
            if first_frame is None or first_frame.size == 0:
                logger.error("Không đọc được ảnh nguồn: %s", source_text)
                return EXIT_SOURCE_ERROR
        else:
            capture_source: str | int = int(source_text) if source_text.isdigit() else source_text
            capture = cv2.VideoCapture(capture_source)
            if not capture.isOpened():
                logger.error("Không mở được nguồn: %s", source_text)
                return EXIT_SOURCE_ERROR
            reported_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
            if np.isfinite(reported_fps) and reported_fps > 0.0:
                fps_source = reported_fps
            first_frame = None

        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            json_file = args.json_out.open("w", encoding="utf-8")
        pipeline_kwargs: dict[str, Any] = {"weights_dir": args.weights_dir}
        if cfg["app"]["mode"] == "traffic":
            pipeline_kwargs["enable_worker"] = not still
            pipeline_kwargs["m1_model_path"] = args.m1_model
            pipeline_kwargs["m3_model_path"] = args.m3_model
        try:
            pipeline = create_pipeline(cfg, loaded.plate_rules, **pipeline_kwargs)
        except Exception as exc:
            logger.error("Không khởi tạo được pipeline/mô hình: %s", exc)
            return EXIT_CONFIG_OR_CONTRACT_ERROR

        def emit(frame: np.ndarray, timestamp: float, image_mode: bool) -> bool:
            nonlocal writer, frame_index
            frame_index += 1
            result = pipeline.process_image(frame) if image_mode else pipeline.process_frame(frame, timestamp)
            if hasattr(result, "blur_faces_active"):
                result.blur_faces_active = bool(cfg["privacy"].get("blur_faces", False)) if result.mode == "security" else False
                result.blur_plates_active = bool(cfg["privacy"].get("blur_plates", False)) if result.mode == "traffic" else False
            annotated = draw_frame_annotations(frame, result, cfg)
            if args.output is not None:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                if image_mode:
                    if not cv2.imwrite(str(args.output), annotated):
                        raise OSError(f"Không ghi được ảnh đầu ra: {args.output}")
                else:
                    if writer is None:
                        h, w = annotated.shape[:2]
                        writer = cv2.VideoWriter(
                            str(args.output), cv2.VideoWriter_fourcc(*"mp4v"),
                            fps_source, (w, h),
                        )
                        if hasattr(writer, "isOpened") and not writer.isOpened():
                            raise OSError(f"Không mở được video đầu ra: {args.output}")
                    writer.write(annotated)
            if json_file is not None:
                json_file.write(json.dumps(_jsonable(result), ensure_ascii=False) + "\n")
            if show:
                cv2.imshow("edge-alpr", annotated)
                key = cv2.waitKey(0 if image_mode else 1) & 0xFF
                if key in (ord("q"), 27):
                    return False
                if cfg["app"]["mode"] == "traffic" and key == ord("p"):
                    cfg["privacy"]["blur_plates"] = not bool(cfg["privacy"].get("blur_plates", False))
                elif cfg["app"]["mode"] == "security" and key in (ord("b"), ord("f")):
                    cfg["privacy"]["blur_faces"] = not bool(cfg["privacy"].get("blur_faces", False))
            return True

        if still:
            emit(first_frame, 0.0, True)
        else:
            while args.max_frames is None or frame_index < args.max_frames:
                ok, frame = capture.read()
                if not ok or frame is None:
                    break
                if live:
                    timestamp = time.monotonic()
                else:
                    position_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                    timestamp = position_ms / 1000.0 if position_ms > 0.0 else frame_index / fps_source
                if not emit(frame, timestamp, False):
                    break
        return EXIT_SUCCESS
    except Exception as exc:
        logger.exception("Lỗi suy luận/ghi đầu ra: %s", exc)
        return EXIT_RUNTIME_INFERENCE_ERROR
    finally:
        if json_file is not None:
            json_file.close()
        if writer is not None:
            writer.release()
        if capture is not None:
            capture.release()
        if show:
            cv2.destroyAllWindows()
        if pipeline is not None:
            try:
                pipeline.shutdown()
            except Exception:
                logger.exception("Lỗi khi shutdown pipeline")

def main(argv: Sequence[str] | None = None) -> int:
    """Run the v5 CLI directly for an image, video, or live stream."""
    supplied_args = list(sys.argv[1:] if argv is None else argv)
    return _main_v5(supplied_args)


if __name__ == "__main__":
    sys.exit(main())
